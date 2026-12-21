#!/usr/bin/env python3
"""
[6부-1] CARLA 학습 데이터 수집 (개선 모델용)

'익숙한 도로' 가정: 시연할 맵(Town10HD_Opt) 한 곳에서 짧은 주행 구간(에피소드)을 반복해
시맨틱 카메라 4대 + 위 50m 정답 카메라를 모은다. 출발 위치와 다른 차량 배치는 에피소드마다 바뀐다.
카메라 배치는 stage5_record.py와 같다 (Cam2BEV 1_FRLR 배치, 원점 = 뒷바퀴 축).
5부 시연 녹화(seed 0)는 학습에 넣지 않고 시험용으로 남긴다. 그래서 이 스크립트의 기본 seed는 1이다.

저장 (에피소드마다 npz 하나, 모델 입력 크기로 줄여서)
  ~/rv/carla_train/<맵>/ep_000.npz
    cams : (n, 4, 120, 192, 3) uint8  카메라 4대 Cityscapes 색 (front, rear, left, right)
    top  : (n, 160, 256, 3)    uint8  정답 조감도 색 (화면 오른쪽 = 차 앞, 위 = 차 왼쪽)
    pose : (n, 5)              float32 x, y, z, yaw, 속도(km/h)
  같은 폴더의 ep_000.json: 맵, 출발 위치, 다른 차량 수 등

실행
  1) CARLA 서버: ./CarlaUE4.sh -prefernvidia -quality-level=Low -RenderOffScreen -nosound
  2) python stage6_collect.py --test     # 2분 시험: 속도·용량을 재서 전체 예상 시간을 출력
     python stage6_collect.py            # 본 수집 (중간에 끊겨도 다시 실행하면 이어서 함)
"""
import argparse
import json
import math
import queue
import random
import shutil
import time
from pathlib import Path

import carla
import cv2
import numpy as np

# 카메라 배치 (stage5_record.py와 같음, 설명은 그쪽 참고)
CAM2BEV_RIG = {
    "front": dict(x=1.7, y=0.0, z=1.4, yaw=0.0),
    "rear": dict(x=-0.6, y=0.0, z=1.4, yaw=180.0),
    "left": dict(x=0.5, y=0.5, z=1.5, yaw=90.0),
    "right": dict(x=0.5, y=-0.5, z=1.5, yaw=-90.0),
}
CAM_NAMES = ["front", "rear", "left", "right"]
# 모델 입력 크기로 바로 줄이므로 원본의 절반 해상도로 찍는다 (시야각과 가로세로 비율은 그대로 → 기하는 같음)
SEM_W, SEM_H, SEM_FOV = 482, 206, 120.0
TOP_Z, TOP_W, TOP_H = 50.0, 482, 302
TOP_FOV = math.degrees(2 * math.atan(482.0 / 682.578))
TOP_YAW = -90.0
CAM_OUT, BEV_OUT = (192, 120), (256, 160)          # (가로, 세로): 카메라 입력, 정답 조감도

# 맵:목표 장수. 여러 맵을 쓰려면 --towns "Town01:1600,Town03:2000,..." 처럼 준다
DEFAULT_TOWNS = "Town10HD_Opt:10000"


def rear_axle_x(vehicle):
    tf = vehicle.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    wheels = vehicle.get_physics_control().wheels
    for scale in (100.0, 1.0):
        xs = []
        for w in wheels:
            dx, dy = w.position.x / scale - tf.location.x, w.position.y / scale - tf.location.y
            xs.append(dx * math.cos(yaw) + dy * math.sin(yaw))
        rear = sorted(xs)[:2]
        if len(rear) == 2 and -4.0 < sum(rear) / 2 < 0.0:
            return sum(rear) / 2
    return -1.4


def sem_rgb(image, out_wh):
    """시맨틱 영상 → Cityscapes 색(RGB) → 최근접 축소 (색이 섞이지 않게)."""
    image.convert(carla.ColorConverter.CityScapesPalette)
    bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)[:, :, :3]
    return cv2.resize(bgr[:, :, ::-1], out_wh, interpolation=cv2.INTER_NEAREST)


class Collector:
    def __init__(self, args):
        self.args = args
        self.client = carla.Client(args.host, args.port)
        self.client.set_timeout(120.0)
        self.tm = self.client.get_trafficmanager(args.tm_port)
        self.world = self.client.get_world()
        self.original = self.world.get_settings()
        self.npc_ids, self.ego, self.sensors, self.queues = [], None, [], {}

    # --- 맵 ---------------------------------------------------------------
    def load_town(self, town):
        self.clear_npcs()
        self.world.apply_settings(self.original)           # 비동기로 돌려놓고 맵을 바꾼다
        self.tm.set_synchronous_mode(False)
        if not self.world.get_map().name.endswith(town):
            print(f"\n맵 불러오는 중: {town}")
            self.world = self.client.load_world(town)
        s = self.world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = self.args.dt
        self.world.apply_settings(s)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(self.args.seed)
        self.tm.set_global_distance_to_leading_vehicle(2.5)
        self.spawn_points = self.world.get_map().get_spawn_points()
        self.spawn_npcs()

    def spawn_npcs(self):
        bps = [bp for bp in self.world.get_blueprint_library().filter("vehicle.*")
               if bp.has_attribute("number_of_wheels") and int(bp.get_attribute("number_of_wheels")) == 4]
        pts = list(self.spawn_points)
        random.shuffle(pts)
        n = min(self.args.npc, max(0, len(pts) - 20))       # 내 차가 출발할 자리를 남겨 둔다
        batch = []
        for sp in pts[:n]:
            bp = random.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            batch.append(carla.command.SpawnActor(bp, sp).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, self.tm.get_port())))
        self.npc_ids = [r.actor_id for r in self.client.apply_batch_sync(batch, True) if not r.error]
        for _ in range(20):
            self.world.tick()

    def clear_npcs(self):
        if self.npc_ids:
            self.client.apply_batch_sync([carla.command.DestroyActor(i) for i in self.npc_ids], True)
        self.npc_ids = []

    # --- 내 차 + 센서 -------------------------------------------------------
    def spawn_ego(self):
        bp = self.world.get_blueprint_library().find(self.args.vehicle)
        bp.set_attribute("role_name", "hero")
        pts = list(self.spawn_points)
        random.shuffle(pts)
        for sp in pts:
            self.ego = self.world.try_spawn_actor(bp, sp)
            if self.ego is not None:
                break
        if self.ego is None:
            raise RuntimeError("내 차를 놓을 빈 자리가 없습니다")
        for _ in range(5):
            self.world.tick()
        ox = rear_axle_x(self.ego)
        lib = self.world.get_blueprint_library()

        def cam(tf, w, h, fov):
            b = lib.find("sensor.camera.semantic_segmentation")
            b.set_attribute("image_size_x", str(w))
            b.set_attribute("image_size_y", str(h))
            b.set_attribute("fov", f"{fov:.4f}")
            return self.world.spawn_actor(b, tf, attach_to=self.ego)

        specs = {n: (carla.Transform(carla.Location(x=c["x"] + ox, y=-c["y"], z=c["z"]), carla.Rotation(yaw=-c["yaw"])), SEM_W, SEM_H, SEM_FOV)
                 for n, c in CAM2BEV_RIG.items()}
        specs["top"] = (carla.Transform(carla.Location(x=ox, z=TOP_Z), carla.Rotation(pitch=-90.0, yaw=TOP_YAW)), TOP_W, TOP_H, TOP_FOV)
        self.queues = {}
        for name, (tf, w, h, fov) in specs.items():
            s = cam(tf, w, h, fov)
            self.sensors.append(s)
            self.queues[name] = queue.Queue()
            s.listen(self.queues[name].put)
        self.ego.set_autopilot(True, self.tm.get_port())
        self.tm.ignore_lights_percentage(self.ego, self.args.ignore_lights)
        return ox, self.ego.get_transform()

    def destroy_ego(self):
        for s in self.sensors:
            s.stop()
            s.destroy()
        self.sensors = []
        if self.ego is not None:
            self.ego.destroy()
            self.ego = None
        for q in self.queues.values():
            while not q.empty():
                q.get_nowait()

    def tick(self):
        frame = self.world.tick()
        got = {}
        for name, q in self.queues.items():
            while True:
                img = q.get(timeout=30.0)
                if img.frame == frame:
                    got[name] = img
                    break
        return got

    # --- 에피소드 -----------------------------------------------------------
    def episode(self, n_target):
        """내 차를 새로 놓고 달리며, 0.5초마다(그리고 2m 이상 움직였을 때만) 저장한다."""
        a = self.args
        ox, start = self.spawn_ego()
        every = max(1, round(a.save_interval / a.dt))
        cams, tops, poses = [], [], []
        last_xy, ticks, ticks_since_save = None, 0, 0
        try:
            for _ in range(int(2.0 / a.dt)):                # 출발 대기 2초
                self.tick()
            while len(cams) < n_target:
                imgs = self.tick()
                ticks += 1
                ticks_since_save += 1
                if ticks_since_save * a.dt > a.stuck_seconds:
                    break                                     # 오래 멈춰 있으면 이 에피소드는 끝
                if ticks % every:
                    continue
                tf = self.ego.get_transform()
                xy = (tf.location.x, tf.location.y)
                if last_xy is not None and math.dist(xy, last_xy) < a.min_move:
                    continue                                  # 거의 안 움직였으면 같은 장면이라 건너뜀
                cams.append(np.stack([sem_rgb(imgs[n], CAM_OUT) for n in CAM_NAMES]))
                tops.append(sem_rgb(imgs["top"], BEV_OUT))
                poses.append([tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw,
                              self.ego.get_velocity().length() * 3.6])
                last_xy, ticks_since_save = xy, 0
        finally:
            self.destroy_ego()
        meta = dict(n=len(cams), start=[start.location.x, start.location.y, start.rotation.yaw], npc=len(self.npc_ids),
                    origin_x_from_vehicle_center=ox, vehicle=a.vehicle, dt=a.dt, save_interval=a.save_interval)
        return cams, tops, poses, meta


def main():
    ap = argparse.ArgumentParser(description="6부-1: CARLA 학습 데이터 수집")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--towns", default=DEFAULT_TOWNS, help="맵:장수,맵:장수,...")
    ap.add_argument("--episode", type=int, default=60, help="에피소드당 장수 (0.5초 간격이면 30초 주행)")
    ap.add_argument("--save-interval", type=float, default=0.5, help="저장 간격(시뮬레이션 초)")
    ap.add_argument("--dt", type=float, default=0.1, help="tick 한 번의 시뮬레이션 시간")
    ap.add_argument("--min-move", type=float, default=2.0, help="이만큼(m) 움직였을 때만 저장")
    ap.add_argument("--stuck-seconds", type=float, default=20.0, help="이만큼 저장이 없으면 에피소드를 끝냄")
    ap.add_argument("--npc", type=int, default=70)
    ap.add_argument("--npc-refresh", type=int, default=10, help="에피소드 몇 개마다 다른 차량을 새로 배치할지")
    ap.add_argument("--ignore-lights", type=int, default=30, help="내 차가 신호를 무시하는 비율(%%): 정지 시간을 줄임")
    ap.add_argument("--vehicle", default="vehicle.tesla.model3")
    ap.add_argument("--seed", type=int, default=1, help="5부 시연 녹화는 0을 썼으므로 1부터 (에피소드마다 seed와 번호로 난수를 다시 정함)")
    ap.add_argument("--test", action="store_true", help="첫 맵에서 20장만 모아 속도·용량을 재고 전체 예상 시간을 출력")
    ap.add_argument("--out", default="~/rv/carla_train")
    args = ap.parse_args()

    random.seed(args.seed)
    plan = [(t.split(":")[0], int(t.split(":")[1])) for t in args.towns.split(",")]
    if args.test:
        plan_full, plan = plan, [(plan[0][0], 20)]
        args.episode = 20
    root = Path(args.out).expanduser() / ("_test" if args.test else "")
    root.mkdir(parents=True, exist_ok=True)
    total = sum(n for _, n in plan)
    free_gb = shutil.disk_usage(root).free / 1e9
    print(f"저장 위치: {root} | 목표 {total:,}장 | 남은 디스크 {free_gb:.1f}GB")

    col = Collector(args)
    t_start, done_all, new = time.time(), 0, 0          # done_all: 디스크에 있는 것 포함, new: 이번 실행에서 모은 것
    try:
        for town, quota in plan:
            tdir = root / town
            tdir.mkdir(exist_ok=True)
            have = sum(json.loads(p.read_text())["n"] for p in tdir.glob("ep_*.json"))
            if have >= quota:
                print(f"{town}: 이미 {have}장 (건너뜀)")
                done_all += have
                continue
            done_all += have
            ep = len(list(tdir.glob("ep_*.json")))
            random.seed(args.seed * 1_000_003 + ep)               # 에피소드 번호로 난수를 정함 → 다시 실행해도 같은 출발이 반복되지 않음
            col.load_town(town)
            while have < quota:
                random.seed(args.seed * 1_000_003 + ep)
                if ep > 0 and ep % args.npc_refresh == 0:        # 가끔 다른 차량을 새로 배치해 교통 상황을 바꿈
                    col.clear_npcs()
                    col.spawn_npcs()
                t0 = time.time()
                cams, tops, poses, meta = col.episode(min(args.episode, quota - have))
                if meta["n"] == 0:
                    continue
                np.savez_compressed(tdir / f"ep_{ep:03d}.npz", cams=np.stack(cams), top=np.stack(tops),
                                    pose=np.array(poses, np.float32))
                (tdir / f"ep_{ep:03d}.json").write_text(json.dumps({"town": town, **meta}))
                have += meta["n"]
                done_all += meta["n"]
                new += meta["n"]
                rate = new / (time.time() - t_start)
                print(f"{town} ep{ep:03d}: {meta['n']}장 ({time.time() - t0:.0f}초) | {town} {have}/{quota} | "
                      f"전체 {done_all}/{total} | {rate:.1f}장/초, 남은 시간 약 {(total - done_all) / max(rate, 1e-6) / 60:.0f}분")
                ep += 1
    finally:
        col.destroy_ego()
        col.clear_npcs()
        col.world.apply_settings(col.original)
        col.tm.set_synchronous_mode(False)

    size_mb = sum(p.stat().st_size for p in root.rglob("*.npz")) / 1e6
    el = time.time() - t_start
    print(f"\n완료: 전체 {done_all:,}장 (이번 실행 {new:,}장, {el / 60:.1f}분), {size_mb:.0f}MB → {root}")
    if args.test:
        full = sum(n for _, n in plan_full)
        per = el / max(new, 1)
        print(f"\n■ 본 수집 예상 ({full:,}장, 맵 {len(plan_full)}개)")
        print(f"  시간: 약 {(full * per + 60 * len(plan_full)) / 60:.0f}분 (맵 불러오기 1분씩 포함, 이번 시험은 맵 불러오기와 출발 대기 포함이라 조금 크게 잡힘)")
        print(f"  용량: 약 {size_mb / max(done_all, 1) * full:.0f}MB")
        print("  시험 폴더는 지워도 됩니다:", root)
    else:
        print(f"드라이브에 올리기: cd {root.parent} && zip -rq carla_train.zip {root.name}")


if __name__ == "__main__":
    main()
