# MEASURED_THROUGHPUT.md — measured, never estimated

All values below are pasted verbatim from command output (see the command shown).

## 0.1 Laptop environment (captured 2026-12-13T20:35:33+05:30)

```
$ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
name, memory.total [MiB], driver_version
NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, 580.196.07
$ df -T (project drive, home)
Filesystem     Type   Size  Used Avail Use% Mounted on
/dev/sda1      exfat  1.9T 1006G  858G  54% <local path>
/dev/nvme0n1p6 ext4   334G  298G   20G  94% /
$ nproc; free -h
16
               total        used        free      shared  buff/cache   available
Mem:            14Gi       7.0Gi       481Mi        65Mi       7.4Gi       7.8Gi
$ uname -r; python3 --version; uv --version; ffmpeg -version | head -1; tmux -V; rclone version | head -1; git --version
7.0.0-44-generic
Python 3.13.11
uv 0.13.10 (x86_64-unknown-linux-gnu)
ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers
tmux 3.4
rclone v1.76.0
git version 2.43.0
```

Implications: GPU has 6 GB VRAM (reports assumed 8 GB); project drive is exFAT (no symlinks,
no Unix perms -> DVC cache.type=copy, venv on internal disk); internal disk has <20 GB free.

## 0.1b Colab VM smoke test (colab CLI, CPU runtime)

```
$ colab run -s gat-smoke-cpu colab_hello.py   (2026-12-13 20:34:03 -> 20:34:14 IST, VM released)
colab-ok 3.13.18 3.13.18
(condensed) nproc: 2 | Mem total: 12G | /content: overlay 226G
```

## 0.1c RWF-2000 browser download rate

```
$ stat size delta over 30 s on RWF-2000._H9aTMjD.zip.part -> 1.17 MB/s (2026-12-13 ~20:35 IST)
```

## Colab CU/hour rates

See D-007: A100 high-RAM ≈ 12 CU/h (author-reported); L4 ≈ 1.7–1.9, T4 ≈ 1.2 CU/h (unverified blog estimates; measured Colab use is in the ledger).

## Extraction throughput (appended by code)

| stage | dataset | setting | clips | frames | throughput | per clip | VRAM | disk | GPU | time |
|---|---|---|---|---|---|---|---|---|---|---|
| det pilot | rwf2000 | yolo11s.pt imgsz=640 T≤64 | 50 clips | 3200 frames | 134.0 frames/s | 0.48 s/clip | peak 556 MiB | 18.5 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T20:11:03+00:00 |
| det pilot | rwf2000 | yolo11m.pt imgsz=640 T≤64 | 50 clips | 3200 frames | 93.1 frames/s | 0.69 s/clip | peak 1027 MiB | 17.0 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T20:14:16+00:00 |
| det pilot | rwf2000 | yolo11x.pt imgsz=640 T≤64 | 50 clips | 3200 frames | 48.1 frames/s | 1.33 s/clip | peak 1773 MiB | 16.8 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T20:22:00+00:00 |
| det pilot | rwf2000 | yolo11m.pt imgsz=1280 T≤64 | 50 clips | 3200 frames | 26.1 frames/s | 2.45 s/clip | peak 3896 MiB | 17.8 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T20:23:28+00:00 |
| det pilot | rwf2000 | yolo11x.pt imgsz=1280 T≤64 | 50 clips | 3200 frames | 12.7 frames/s | 5.06 s/clip | peak 1773 MiB | 18.3 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T20:26:35+00:00 |
| det full | rwf2000 | yolo11x.pt imgsz=640 T≤64 | 2000 clips | 128000 frames | 39.3 frames/s | 1.63 s/clip | peak 2317 MiB | 16.8 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T20:31:26+00:00 |
| det full | scvd | yolo11x.pt imgsz=640 T≤64 | 481 clips | 29640 frames | 47.9 frames/s | 1.29 s/clip | peak 1448 MiB | 15.0 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T21:26:21+00:00 |
| det pilot | rwf2000 | yolo11x.pt imgsz=1280 T≤64 | 543 clips | 34752 frames | 12.7 frames/s | 5.05 s/clip | peak 2318 MiB | 14.4 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T21:37:14+00:00 |
| det full | rlvs | yolo11x.pt imgsz=640 T≤64 | 2000 clips | 127108 frames | 41.5 frames/s | 1.53 s/clip | peak 2318 MiB | 16.5 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-13T22:23:17+00:00 |
| pose pilot | rwf2000 | RTMW-l 256x192 ORT-CUDA batch 64 | 49 clips | 8474 crops | 132.4 crops/s | 1.31 s/clip | 1161 MiB used (nvidia-smi, whole GPU) | 169.2 KiB/clip | laptop | 2026-12-14T00:07:02+00:00 |
| pose full | rwf2000 | RTMW-l 256x192 ORT-CUDA batch 64 | 2000 clips | 382601 crops | 130.8 crops/s | 1.46 s/clip | 1161 MiB used (nvidia-smi, whole GPU) | 185.7 KiB/clip | laptop | 2026-12-14T00:08:42+00:00 |
| pose full | scvd | RTMW-l 256x192 ORT-CUDA batch 64 | 481 clips | 65350 crops | 151.6 crops/s | 0.90 s/clip | 1161 MiB used (nvidia-smi, whole GPU) | 134.0 KiB/clip | laptop | 2026-12-14T00:57:44+00:00 |
| pose full | rlvs | RTMW-l 256x192 ORT-CUDA batch 64 | 2000 clips | 391928 crops | 162.1 crops/s | 1.21 s/clip | 1153 MiB used (nvidia-smi, whole GPU) | 197.2 KiB/clip | laptop | 2026-12-14T01:05:10+00:00 |
| 2026-12-14 | train_pg smoke L4 RWF | 2 seeds x 3 epochs | 1352 train / 227 val | 13.6 s total (~4.5 s/epoch for 2 seeds), peak 1.44 GiB | laptop RTX (6 GB), Hockey det running alongside |
| det full | hockey | yolo11x.pt imgsz=640 T≤64 | 1000 clips | 41056 frames | 40.1 frames/s | 1.02 s/clip | peak 1882 MiB | 13.1 KiB/clip | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-14T05:44:07+00:00 |
| pose full | hockey | RTMW-l 256x192 ORT-CUDA batch 64 | 1000 clips | 184287 crops | 123.8 crops/s | 1.49 s/clip | 1169 MiB used (nvidia-smi, whole GPU) | 182.8 KiB/clip | laptop | 2026-12-14T06:01:54+00:00 |
| lift3d pilot | rwf2000 | MotionBERT-lite DSTformer flip-TTA T32 K6 batch 128 | 50 clips | 195 slots | 30.8 slots/s (GPU) | 6.02 clips/s end-to-end | peak 1091.3 MiB | GPU shared with train_pg queue | NVIDIA GeForce RTX 4050 Laptop GPU | 2026-12-14T15:43:55+00:00 |
