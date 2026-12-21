#!/usr/bin/env python3
"""
[5부-1] CARLA 확인 영상용 녹화

차량에 Cam2BEV(1_FRLR)와 같은 배치의 시맨틱 카메라 4대를 달고 자율주행으로 녹화한다.
학습에는 쓰지 않는다. Colab(RV_05)에서 학습된 모델에 넣어 블록 화면을 만들고, 실제 CARLA 화면과 나란히 놓는다.

저장하는 것 (프레임마다, 기본 10장/초)
  sem/front, sem/rear, sem/left, sem/right : 시맨틱 카메라 4대, Cityscapes 색 PNG (964×412)
  sem/top                                  : (선택) 위 50m에서 내려다본 시맨틱 카메라 = CARLA 정답 조감도 (964×604)
  rgb/                                     : 렌더러의 가상 카메라와 같은 자리의 RGB 3인칭 화면 (JPG)
  trajectory.csv                           : 내 차 위치·방향·속도 (경로 화살표용)
  rig.json                                 : 모든 센서의 위치·각도·해상도·시야각

실행
  1) CARLA 서버 (CARLA 폴더에서)
       ./CarlaUE4.sh -prefernvidia -quality-level=Low -RenderOffScreen -nosound
  2) 다른 터미널에서
       conda activate cits_backend
       python stage5_record.py --test             # 시험: 10장 + preview.jpg + 점검 출력
       python stage5_record.py --seconds 60       # 본 녹화
"""
import argparse
import csv
import json
import math
import queue
import random
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import carla
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 1. 카메라 배치
# ---------------------------------------------------------------------------
# Cam2BEV 1_FRLR 설정 파일(preprocessing/camera_configs/1_FRLR/*.yaml) 값.
#   좌표: x 앞(+), y 왼쪽(+), z 위(+), 단위 m / yaw: 왼쪽으로 돌리면 +, pitch·roll 0
#   K: fx 278.283, fy 408.1295, 주점 (482, 302) → 가로 시야각 120°, 원본 964×604
# CARLA 좌표는 y가 오른쪽(+), yaw는 오른쪽으로 돌리면 + 이므로 y와 yaw의 부호를 뒤집는다.
CAM2BEV_RIG = {
    "front": dict(x=1.7, y=0.0, z=1.4, yaw=0.0),
    "rear": dict(x=-0.6, y=0.0, z=1.4, yaw=180.0),
    "left": dict(x=0.5, y=0.5, z=1.5, yaw=90.0),
    "right": dict(x=0.5, y=-0.5, z=1.5, yaw=-90.0),
}
# CARLA 카메라는 픽셀이 정사각형이다. 가로 시야각 120°(초점거리 278.28px)로 964×412를 찍으면
# 세로 시야각이 Cam2BEV와 같아진다(412 = 2 × 278.28 × 302 / 408.13). Colab에서 세로로 늘려 쓴다.
SEM_W, SEM_H, SEM_FOV = 964, 412, 120.0

# 정답 카메라: drone.yaml = 차량 원점 바로 위 50m, fx = fy = 682.578, 964×604 → 가로 시야각 약 70.5°
TOP_Z, TOP_W, TOP_H = 50.0, 964, 604
TOP_FOV = math.degrees(2 * math.atan(482.0 / 682.578))
# CARLA에서 pitch −90으로 내려다볼 때 yaw −90이면 화면 오른쪽 = 차량 앞, 화면 위 = 차량 왼쪽 (Cam2BEV 조감도와 같은 방향)
TOP_YAW = -90.0

# 3인칭 RGB: 블록 렌더러의 VirtualCamera(back=11, height=8, pitch 28°, fov 75°)와 같은 자리·각도
CHASE = dict(back=11.0, z=8.0, pitch=-28.0, fov=75.0)

# CityScapesPalette에서 '승용차' 색. 시험 모드에서 내 차 차체가 카메라에 얼마나 보이는지 재는 데 쓴다.
CAR_BGR = (142, 0, 0)


# ---------------------------------------------------------------------------
# 2. 보조 함수
# ---------------------------------------------------------------------------
def gpu_memory_used_mb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def rear_axle_x(vehicle):
    """뒷바퀴 축의 위치(차량 원점 기준 앞쪽 m). 바퀴 위치는 월드 좌표로 나오며, 버전에 따라 cm 단위다."""
    tf = vehicle.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    wheels = vehicle.get_physics_control().wheels
    for scale in (100.0, 1.0):                      # cm로 먼저 해 보고, 말이 안 되면 m로
        xs = []
        for w in wheels:
            dx, dy = w.position.x / scale - tf.location.x, w.position.y / scale - tf.location.y
            xs.append(dx * math.cos(yaw) + dy * math.sin(yaw))
        rear = sorted(xs)[:2]
        if len(rear) == 2 and -4.0 < sum(rear) / 2 < 0.0:
            return sum(rear) / 2
    return None


def spawn_sensor(world, vehicle, kind, tf, w, h, fov):
    bp = world.get_blueprint_library().find(kind)
    bp.set_attribute("image_size_x", str(w))
    bp.set_attribute("image_size_y", str(h))
    bp.set_attribute("fov", f"{fov:.4f}")
    bp.set_attribute("sensor_tick", "0.0")
    if bp.has_attribute("motion_blur_intensity"):
        bp.set_attribute("motion_blur_intensity", "0.0")
    return world.spawn_actor(bp, tf, attach_to=vehicle)


def to_bgr(image, semantic):
    """carla.Image → BGR 배열. 시맨틱은 태그 번호(빨강 채널) 대신 Cityscapes 색으로 바꿔 저장한다.
    색으로 두면 CARLA 버전마다 다른 태그 번호와 상관없이 Cam2BEV 변환표(색 → 클래스)를 그대로 쓸 수 있다."""
    if semantic:
        image.convert(carla.ColorConverter.CityScapesPalette)
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return arr[:, :, :3].copy()


def preview(bgr):
    """확인용 한 장: 위 두 줄 = 시맨틱 카메라 4대, 아래 줄 = 3인칭 RGB와 정답 카메라."""
    def tile(im, w, h, label):
        t = cv2.resize(im, (w, h))
        cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return t
    rows = [np.hstack([tile(bgr["front"], 482, 206, "front"), tile(bgr["rear"], 482, 206, "rear")]),
            np.hstack([tile(bgr["left"], 482, 206, "left"), tile(bgr["right"], 482, 206, "right")])]
    bottom = [tile(bgr["chase"], 482, 271, "chase (RGB)")]
    bottom.append(tile(bgr["top"], 482, 302, "top (GT): forward = right") if "top" in bgr else np.zeros((302, 482, 3), np.uint8))
    bottom = [cv2.copyMakeBorder(t, 0, 302 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in bottom]
    return np.vstack(rows + [np.hstack(bottom)])


# ---------------------------------------------------------------------------
# 3. 메인
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="5부-1: CARLA 확인 영상용 녹화")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--town", default="Town10HD_Opt", help="이미 이 맵이 떠 있으면 다시 불러오지 않음")
    ap.add_argument("--seconds", type=float, default=60.0, help="녹화 길이(시뮬레이션 시간, 초)")
    ap.add_argument("--save-hz", type=int, default=10, help="초당 저장 장수 (시뮬레이션은 20Hz)")
    ap.add_argument("--warmup", type=int, default=80, help="저장 전 대기 tick 수 (차가 자리 잡고 출발하는 시간)")
    ap.add_argument("--npc", type=int, default=50, help="함께 달릴 다른 차량 수")
    ap.add_argument("--vehicle", default="vehicle.tesla.model3")
    ap.add_argument("--origin", choices=["center", "rear_axle"], default="rear_axle",
                    help="Cam2BEV 좌표의 원점을 CARLA 차의 어디에 둘지 (아래 설명 참고)")
    ap.add_argument("--no-top", action="store_true", help="정답(위 50m) 카메라를 달지 않음")
    ap.add_argument("--chase-size", default="1280x720")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ignore-lights", action="store_true", help="내 차가 신호를 무시하고 계속 달림 (빨간불에 오래 서 있을 때)")
    ap.add_argument("--test", action="store_true", help="10장만 찍고 preview.jpg와 점검 결과를 출력")
    ap.add_argument("--rgb-cams", action="store_true",
                    help="시맨틱 카메라 4대와 같은 자리에 RGB 카메라 4대를 더 달아 rgb4/에 저장 (발표 자료용 사진)")
    ap.add_argument("--out", default="~/rv/carla_rec")
    args = ap.parse_args()
    # --origin
    #   rear_axle: 뒷바퀴 축에 맞춘다 (기본). Cam2BEV 정답에서 내 차가 조감도 가운데보다 약 1.3m 앞에 있어
    #              Cam2BEV 원점은 뒷바퀴 축으로 보이고, 12/5 시험에서 앞 카메라에 Cam2BEV처럼 보닛(약 21%)이 보였다.
    #   center   : CARLA 차량 원점(차체 가운데 바닥)에 맞춘다. 12/5 시험에서 뒤 카메라의 34%를 지붕이 가렸다.
    #   어느 쪽이든 카메라·정답 카메라·3인칭 카메라가 같은 원점을 쓰므로, 서로의 상대 위치는 Cam2BEV와 같다.

    random.seed(args.seed)
    np.random.seed(args.seed)
    n_save = 10 if args.test else int(round(args.seconds * args.save_hz))
    every = max(1, round(20 / args.save_hz))
    out = Path(args.out).expanduser() / ("test" if args.test else time.strftime("%m%d_%H%M"))
    out.mkdir(parents=True, exist_ok=True)
    need_mb = n_save * (0.6 if not args.no_top else 0.5)   # 12/5 시험: 10세트에 6MB
    free_mb = shutil.disk_usage(out).free / 1e6
    print(f"저장 위치: {out} | 예상 용량 약 {need_mb:.0f}MB, 남은 공간 {free_mb:.0f}MB")
    if free_mb < 2 * need_mb + 500:
        raise SystemExit("남은 디스크 공간이 부족합니다. --out을 다른 곳으로 하거나 --seconds를 줄이세요.")

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(args.town):
        print(f"맵 불러오는 중: {args.town}")
        world = client.load_world(args.town)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    original = world.get_settings()
    tm = client.get_trafficmanager(args.tm_port)
    sensors, vehicle, npc_ids = [], None, []

    try:
        # --- (1) 동기 모드: world.tick() 한 번에 0.05초, 그 순간의 모든 센서가 같은 frame 번호를 단다
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 0.05
        world.apply_settings(s)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)
        tm.set_global_distance_to_leading_vehicle(2.5)

        # --- (2) 내 차 + 다른 차량
        spawn_points = world.get_map().get_spawn_points()
        random.shuffle(spawn_points)
        vehicle_bp = world.get_blueprint_library().find(args.vehicle)
        vehicle_bp.set_attribute("role_name", "hero")
        for sp in spawn_points:
            vehicle = world.try_spawn_actor(vehicle_bp, sp)
            if vehicle is not None:
                break
        if vehicle is None:
            raise RuntimeError("내 차를 놓을 빈 스폰 지점이 없습니다.")
        used = vehicle.get_transform().location
        npc_bps = [bp for bp in world.get_blueprint_library().filter("vehicle.*")
                   if bp.has_attribute("number_of_wheels") and int(bp.get_attribute("number_of_wheels")) == 4]
        batch = []
        for sp in spawn_points:
            if len(batch) >= args.npc:
                break
            if sp.location.distance(used) < 5.0:
                continue
            bp = random.choice(npc_bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            batch.append(carla.command.SpawnActor(bp, sp).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
        for r in client.apply_batch_sync(batch, True):
            if not r.error:
                npc_ids.append(r.actor_id)
        print(f"내 차 {args.vehicle}, 다른 차량 {len(npc_ids)}대")
        for _ in range(5):
            world.tick()                           # 차가 바닥에 내려앉고 물리 값이 채워지도록

        # --- (3) 원점 정하기
        ox = 0.0
        if args.origin == "rear_axle":
            ra = rear_axle_x(vehicle)
            if ra is None:
                ra = -1.4
                print("뒷바퀴 축 위치를 읽지 못해 -1.4m로 둡니다.")
            ox = ra
        ext = vehicle.bounding_box.extent
        print(f"원점: {args.origin} (차량 원점에서 앞쪽 {ox:+.2f}m) | 차체 길이 {2 * ext.x:.2f}m, 폭 {2 * ext.y:.2f}m, 높이 {2 * ext.z:.2f}m")

        # --- (4) 센서 부착
        rig = {"origin": args.origin, "origin_x_from_vehicle_center": ox, "vehicle": args.vehicle,
               "vehicle_extent": [ext.x, ext.y, ext.z], "town": world.get_map().name,
               "save_hz": args.save_hz, "sim_hz": 20, "sensors": {}}
        specs = {}
        for name, c in CAM2BEV_RIG.items():
            tf = carla.Transform(carla.Location(x=c["x"] + ox, y=-c["y"], z=c["z"]), carla.Rotation(pitch=0.0, yaw=-c["yaw"], roll=0.0))
            specs[name] = ("sensor.camera.semantic_segmentation", tf, SEM_W, SEM_H, SEM_FOV, True)
            if args.rgb_cams:                          # 같은 위치·시야각의 RGB 카메라 (모델 입력에는 쓰지 않음)
                specs[f"rgb_{name}"] = ("sensor.camera.rgb", tf, SEM_W, SEM_H, SEM_FOV, False)
            rig["sensors"][name] = dict(cam2bev=c, carla=dict(x=c["x"] + ox, y=-c["y"], z=c["z"], yaw=-c["yaw"], pitch=0.0),
                                        size=[SEM_W, SEM_H], fov=SEM_FOV, stretch_to=[964, 604])
        if not args.no_top:
            tf = carla.Transform(carla.Location(x=ox, y=0.0, z=TOP_Z), carla.Rotation(pitch=-90.0, yaw=TOP_YAW, roll=0.0))
            specs["top"] = ("sensor.camera.semantic_segmentation", tf, TOP_W, TOP_H, TOP_FOV, True)
            rig["sensors"]["top"] = dict(carla=dict(x=ox, y=0.0, z=TOP_Z, pitch=-90.0, yaw=TOP_YAW), size=[TOP_W, TOP_H], fov=TOP_FOV,
                                         meters_per_pixel=TOP_Z / 682.578)
        cw, ch = (int(v) for v in args.chase_size.split("x"))
        tf = carla.Transform(carla.Location(x=ox - CHASE["back"], y=0.0, z=CHASE["z"]), carla.Rotation(pitch=CHASE["pitch"], yaw=0.0, roll=0.0))
        specs["chase"] = ("sensor.camera.rgb", tf, cw, ch, CHASE["fov"], False)
        rig["sensors"]["chase"] = dict(carla=dict(x=ox - CHASE["back"], y=0.0, z=CHASE["z"], pitch=CHASE["pitch"]), size=[cw, ch], fov=CHASE["fov"])

        queues, semantic = {}, {}
        for name, (kind, tf, w, h, fov, sem) in specs.items():
            sensor = spawn_sensor(world, vehicle, kind, tf, w, h, fov)
            sensors.append(sensor)
            queues[name] = queue.Queue()
            sensor.listen(queues[name].put)
            semantic[name] = sem
        (out / "rig.json").write_text(json.dumps(rig, indent=2, ensure_ascii=False))
        def out_dir(name):
            if name == "chase":
                return out / "rgb"
            if name.startswith("rgb_"):
                return out / "rgb4" / name[4:]
            return out / "sem" / name
        for name in specs:
            out_dir(name).mkdir(parents=True, exist_ok=True)

        def tick_and_collect():
            frame = world.tick()
            got = {}
            for name, q in queues.items():
                while True:
                    img = q.get(timeout=20.0)
                    if img.frame == frame:
                        got[name] = img
                        break
            return frame, got

        vehicle.set_autopilot(True, tm.get_port())
        tm.ignore_lights_percentage(vehicle, 100 if args.ignore_lights else 0)

        # --- (5) 워밍업
        print(f"워밍업 {args.warmup} tick...")
        for _ in range(args.warmup):
            tick_and_collect()
        vram = gpu_memory_used_mb()

        # --- (6) 녹화
        pool = ThreadPoolExecutor(max_workers=4)          # 파일 쓰기는 다른 스레드에서 (시뮬레이션이 덜 기다리게)
        traj = open(out / "trajectory.csv", "w", newline="")
        tw = csv.writer(traj)
        tw.writerow(["k", "frame", "sim_time", "x", "y", "z", "yaw", "pitch", "roll", "speed_kmh"])
        saved, ticks, tick_ms, t_start = 0, 0, [], time.time()
        car_count, car_always = {}, {}
        while saved < n_save:
            t0 = time.perf_counter()
            frame, imgs = tick_and_collect()
            tick_ms.append(1000 * (time.perf_counter() - t0))
            ticks += 1
            if ticks % every:
                continue
            bgr = {name: to_bgr(img, semantic[name]) for name, img in imgs.items()}
            for name, im in bgr.items():
                if name == "chase" or name.startswith("rgb_"):
                    pool.submit(cv2.imwrite, str(out_dir(name) / f"{saved:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                else:
                    pool.submit(cv2.imwrite, str(out / "sem" / name / f"{saved:05d}.png"), im)
            tf = vehicle.get_transform()
            tw.writerow([saved, frame, f"{imgs['front'].timestamp:.3f}", f"{tf.location.x:.3f}", f"{tf.location.y:.3f}",
                         f"{tf.location.z:.3f}", f"{tf.rotation.yaw:.3f}", f"{tf.rotation.pitch:.3f}", f"{tf.rotation.roll:.3f}",
                         f"{vehicle.get_velocity().length() * 3.6:.2f}"])
            if args.test:                              # 내 차 차체가 비치는 픽셀 = 매 장면 '승용차' 색인 픽셀
                for name in CAM2BEV_RIG:
                    is_car = np.all(bgr[name] == CAR_BGR, axis=2)
                    car_count[name] = car_count.get(name, 0) + is_car.mean()
                    car_always[name] = is_car if name not in car_always else (car_always[name] & is_car)
            if saved == 0:
                cv2.imwrite(str(out / "preview.jpg"), preview(bgr))
                if args.rgb_cams:                      # RGB 카메라 4대를 한 장에 (글자 없이) — 위: 앞·뒤, 아래: 좌·우
                    t = {k: cv2.resize(bgr[f"rgb_{k}"], (964, 412)) for k in ("front", "rear", "left", "right")}
                    grid = np.vstack([np.hstack([t["front"], t["rear"]]), np.hstack([t["left"], t["right"]])])
                    cv2.imwrite(str(out / "rgb4_preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
            if saved % 50 == 0 or args.test:
                print(f"[{saved}/{n_save}] 속도 {vehicle.get_velocity().length() * 3.6:5.1f} km/h | 경과 {time.time() - t_start:.0f}초")
        pool.shutdown(wait=True)
        traj.close()

        # --- (7) 결과
        print("\n===== 결과 =====")
        print(f"저장: {saved}세트 → {out}")
        print(f"tick 평균 {np.mean(tick_ms):.0f}ms (약 {1000 / np.mean(tick_ms):.1f} tick/s) | GPU 메모리 {vram} MB")
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
        print(f"용량 {size:.0f}MB")
        if args.test:
            print("\n■ 내 차 차체가 카메라에 비치는 정도 (Cam2BEV는 앞 카메라 아래쪽에 보닛만 보임)")
            for name in CAM2BEV_RIG:
                print(f"  {name:<6} 승용차 색 평균 {car_count[name] / saved:6.1%} | 10장 내내 승용차인 픽셀 {car_always[name].mean():6.1%}")
            print(f"\npreview.jpg를 확인하세요: {out / 'preview.jpg'}")
    finally:
        # 동기 모드를 풀지 않고 끝내면 서버가 tick을 기다리며 멈춘 것처럼 보인다
        world.apply_settings(original)
        tm.set_synchronous_mode(False)
        for sensor in sensors:
            sensor.stop()
            sensor.destroy()
        if npc_ids:
            client.apply_batch([carla.command.DestroyActor(i) for i in npc_ids])
        if vehicle is not None:
            vehicle.destroy()


if __name__ == "__main__":
    main()
