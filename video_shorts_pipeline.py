"""
Video Shorts Pipeline
======================
Полный пайплайн: входное видео → нарезка → обработка с фоном → готовые шорты

Структура папок:
  bg/        — один фоновый видеофайл (для shorts_maker)
  input/     — входное видео для нарезки (опционально)
  output/    — итоговые готовые шорты
  temp/      — временные нарезанные клипы (автоматически)

Использование:
  python video_shorts_pipeline.py input_video.mp4 --bg background.mp4
"""

import subprocess
import re
import os
import sys
import argparse
import shutil
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import ffmpeg
try:
    from tqdm import tqdm
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'tqdm', '-q'])
    from tqdm import tqdm

try:
    from scenedetect import detect, AdaptiveDetector
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'scenedetect[opencv]', '-q'])
    from scenedetect import detect, AdaptiveDetector


# ═══════════════════════════════════════════════════════════════════════════
# ЧАСТЬ 1: НАСТРОЙКИ
# ═══════════════════════════════════════════════════════════════════════════

# Параметры нарезки
CLIP_MIN_LEN = 30.0          # минимальная длина клипа (сек)
CLIP_MAX_LEN = 60.0          # максимальная длина клипа (сек)
SILENCE_THRESHOLD = -30.0    # порог тишины для детекции пауз (dB)
SILENCE_MIN_DURATION = 0.5   # минимальная длительность паузы (сек)

# Параметры shorts_maker
BG_DIR = 'bg'
CLIPS_DIR = 'temp/clips'
OUTPUT_DIR = 'output'

OUTPUT_W = 1080
OUTPUT_H = 1920
OUTPUT_FPS = 30
MAX_DURATION = 240.0

CIRCLE_RATIO_LANDSCAPE = 0.70
CIRCLE_RATIO_PORTRAIT = 0.82

AUDIO_WEIGHTS = '1 1'
AUDIO_BITRATE = '192k'

MAX_WORKERS = os.cpu_count() or 2
GPU_SLOTS = 2

VIDEO_EXT = ('.mp4', '.mov', '.avi', '.mkv', '.webm')


# ════════════════════════════════════════════════════════════════��══════════
# ЧАСТЬ 2: УТИЛИТЫ ВИДЕО
# ═══════════════════════════════════════════════════════════════════════════

def probe_video(path: str) -> Dict:
    """Получает информацию о видео: разрешение, fps, длительность, аудио."""
    try:
        info = ffmpeg.probe(path)
    except ffmpeg.Error as e:
        raise ValueError(f"❌ Не удалось проанализировать {path}: {e.stderr.decode()}")
    
    v = next((s for s in info['streams'] if s['codec_type'] == 'video'), None)
    a = next((s for s in info['streams'] if s['codec_type'] == 'audio'), None)
    
    if not v:
        raise ValueError(f"❌ {path} не содержит видео-поток!")
    
    fps_raw = v.get('r_frame_rate', '30/1').split('/')
    fps = float(fps_raw[0]) / float(fps_raw[1]) if len(fps_raw) == 2 else 30.0
    
    return {
        'width': int(v['width']),
        'height': int(v['height']),
        'fps': fps,
        'duration': float(info['format']['duration']),
        'has_audio': a is not None,
        'sample_rate': int(a['sample_rate']) if a else 44100,
    }


def get_video_duration(video_path: str) -> float:
    """Быстрое получение длительности видео."""
    try:
        info = probe_video(video_path)
        return info['duration']
    except Exception as e:
        raise ValueError(f"❌ Ошибка получения длительности: {e}")


def get_video_dimensions(video_path: str) -> Tuple[int, int]:
    """Получает ширину и высоту видео."""
    try:
        info = probe_video(video_path)
        return info['width'], info['height']
    except Exception as e:
        raise ValueError(f"❌ Ошибка получения разрешения: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# ЧАСТЬ 3: ДЕТЕКЦИЯ ТОЧЕК РЕЗКИ (нарезка)
# ═══════════════════════════════════════════════════════════════════════════

def detect_silences(video_path: str, 
                   noise_threshold: float = SILENCE_THRESHOLD,
                   min_duration: float = SILENCE_MIN_DURATION) -> List[float]:
    """Детектирует концы пауз используя FFmpeg silencedetect."""
    cmd = [
        'ffmpeg', '-i', video_path, '-af',
        f'silencedetect=n={noise_threshold}dB:d={min_duration}',
        '-f', 'null', '-'
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        output = result.stderr + result.stdout
    except subprocess.TimeoutExpired:
        print(f"⚠️  Детекция пауз заняла слишком долго для {video_path}")
        return []
    except Exception as e:
        print(f"⚠️  Ошибка silencedetect: {e}")
        return []

    silence_ends = []
    for line in output.splitlines():
        if 'silence_end' in line:
            match_end = re.search(r'silence_end:\s*([\d\.]+)', line)
            if match_end:
                silence_ends.append(float(match_end.group(1)))
    
    return sorted(set(silence_ends))


def detect_scenes_pyscene(video_path: str) -> List[float]:
    """Детектирует смены сцен используя PySceneDetect."""
    try:
        scene_list = detect(video_path, AdaptiveDetector())
        cut_points = [scene[0].get_seconds() for scene in scene_list[1:]]
        return sorted(set(cut_points))
    except Exception as e:
        print(f"⚠️  Ошибка детекции сцен: {e}")
        return []


def merge_cut_points(scene_cuts: List[float], silence_ends: List[float]) -> List[float]:
    """Объединяет точки резки из разных детекторов, удаляет дубликаты."""
    all_points = set(scene_cuts + silence_ends)
    return sorted(list(all_points))


def group_into_clips(cut_points: List[float], total_duration: float,
                    min_len: float = CLIP_MIN_LEN,
                    max_len: float = CLIP_MAX_LEN) -> List[Tuple[float, float]]:
    """Группирует точки резки в клипы длиной min_len-max_len сек."""
    clips = []
    current_start = 0.0
    cut_points = [p for p in cut_points if 0 < p < total_duration]
    cut_points.append(total_duration)

    while current_start < total_duration:
        ideal_end = current_start + max_len
        min_end = current_start + min_len

        candidates = [p for p in cut_points 
                     if min_end <= p <= min(ideal_end, total_duration)]
        
        if candidates:
            end = max(candidates)
        else:
            end = min(ideal_end, total_duration)

        if end > current_start:  # Проверка на пустые клипы
            clips.append((current_start, end))
        current_start = end

    return clips


# ═══════════════════════════════════════════════════════════════════════════
# ЧАСТЬ 4: ИЗВЛЕЧЕНИЕ КЛИПОВ
# ═══════════════════════════════════════════════════════════════════════════

def extract_clip(video_path: str, output_dir: str, clip_index: int, 
                 start: float, end: float) -> bool:
    """Извлекает клип из видео с crop в 9:16 если нужно."""
    duration = end - start
    output_file = os.path.join(output_dir, f"clip_{clip_index:03d}.mp4")

    try:
        width, height = get_video_dimensions(video_path)
        aspect = 9 / 16
        
        # Определяем нужен ли crop
        if width / height > aspect:  # Горизонтальное
            crop_filter = f"crop=ih*{aspect}:ih:(iw-ow)/2:0"
        else:  # Вертикальное или квадрат
            crop_filter = None

        cmd = ['ffmpeg', '-ss', str(start), '-i', video_path, '-t', str(duration),
               '-c:v', 'libx264', '-c:a', 'aac', '-preset', 'fast']
        
        if crop_filter:
            cmd.extend(['-vf', crop_filter])
        
        cmd.extend(['-y', output_file])

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode != 0:
            print(f"⚠️  Ошибка извлечения клипа {clip_index}: {result.stderr[-200:]}")
            return False
        
        return True
    
    except Exception as e:
        print(f"❌ Ошибка при извлечении клипа {clip_index}: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════
# ЧАСТЬ 5: ОБРАБОТКА SHORTS (shorts_maker логика)
# ═══════════════════════════════════════════════════════════════════════════

def detect_encoder() -> Tuple[str, Dict]:
    """Проверяет доступность h264_nvenc, возвращает (codec, options)."""
    test_cmd = [
        'ffmpeg', '-y', '-f', 'lavfi',
        '-i', 'color=c=black:size=256x256:duration=0.1:rate=30',
        '-vcodec', 'h264_nvenc', '-f', 'null', '-'
    ]
    try:
        result = subprocess.run(test_cmd, capture_output=True, timeout=15)
        if result.returncode == 0:
            return 'h264_nvenc', {'preset': 'p4', 'rc': 'vbr', 'cq': 21}
        else:
            print('⚠️  GPU недоступен, используется CPU (libx264)')
    except Exception as e:
        print(f'⚠️  Ошибка теста GPU: {e}')
    
    return 'libx264', {'preset': 'fast', 'crf': 21}


def make_short(task: Tuple) -> str:
    """Собирает один YouTube Short из клипа и фонового видео."""
    idx, bg_path, clip_path, vcodec, vcodec_opts = task

    clip_name = os.path.splitext(os.path.basename(clip_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f'{clip_name}_short.mp4')

    try:
        bg_info = probe_video(bg_path)
        clip_info = probe_video(clip_path)

        duration = min(clip_info['duration'], MAX_DURATION)

        # Круг адаптируется к aspect ratio клипа
        clip_ar = clip_info['width'] / clip_info['height']
        ratio = CIRCLE_RATIO_LANDSCAPE if clip_ar >= 1.0 else CIRCLE_RATIO_PORTRAIT
        circle_d = int(OUTPUT_W * ratio)
        circle_d -= circle_d % 2

        cx = (OUTPUT_W - circle_d) // 2
        cy = (OUTPUT_H - circle_d) // 2

        # Входные потоки
        bg_in = ffmpeg.input(bg_path, stream_loop=-1, t=duration)
        clip_in = ffmpeg.input(clip_path, t=duration)

        # Фон 1080×1920
        bg_v = (
            bg_in.video
            .filter('scale', OUTPUT_W, OUTPUT_H, force_original_aspect_ratio='increase')
            .filter('crop', OUTPUT_W, OUTPUT_H)
            .filter('fps', OUTPUT_FPS)
            .filter('setsar', '1/1')
        )

        # Клип в круг
        clip_v = (
            clip_in.video
            .filter('scale', circle_d, circle_d, force_original_aspect_ratio='increase')
            .filter('crop', circle_d, circle_d)
            .filter('fps', OUTPUT_FPS)
            .filter('format', 'yuva420p')
            .filter('geq',
                   lum='p(X,Y)',
                   cb='p(X,Y)',
                   cr='p(X,Y)',
                   a=f'if(lte(hypot(X-{circle_d//2},Y-{circle_d//2}),{circle_d//2}),255,0)')
        )

        # Наложение
        video_out = ffmpeg.overlay(bg_v, clip_v, x=cx, y=cy, shortest=1)

        # Аудио
        bg_a = (bg_in.audio if bg_info['has_audio'] else
               ffmpeg.input(f'anullsrc=r={bg_info["sample_rate"]}:cl=stereo', f='lavfi', t=duration).audio)
        
        clip_a = (clip_in.audio if clip_info['has_audio'] else
                 ffmpeg.input(f'anullsrc=r={clip_info["sample_rate"]}:cl=stereo', f='lavfi', t=duration).audio)

        audio_out = ffmpeg.filter([bg_a, clip_a], 'amix', duration='shortest', weights=AUDIO_WEIGHTS)

        # Рендер
        opts = vcodec_opts or {}
        (
            ffmpeg
            .output(
                video_out, audio_out, out_path,
                vcodec=vcodec,
                acodec='aac',
                audio_bitrate=AUDIO_BITRATE,
                format='mp4',
                pix_fmt='yuv420p',
                t=duration,
                movflags='+faststart',
                map_metadata=-1,
                **opts
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True, quiet=True)
        )

        codec_tag = '[GPU]' if vcodec == 'h264_nvenc' else '[CPU]'
        ar_tag = 'landscape' if clip_ar >= 1.0 else 'portrait'
        return f"✅ [{idx:03d}] {clip_name} | {duration:.1f}s | {circle_d}px | {ar_tag} {codec_tag}"

    except ffmpeg.Error as e:
        err_raw = e.stderr.decode('utf-8', errors='replace') if e.stderr else str(e)
        return f"❌ [{idx:03d}] {clip_name}: {err_raw[-100:]}"
    except Exception as e:
        return f"❌ [{idx:03d}] {os.path.basename(clip_path)}: {e}"


def render_task(task: Tuple) -> str:
    """Wrapper для ProcessPoolExecutor."""
    return make_short(task)


# ═══════════════════════════════════════════════════════════════════════════
# ЧАСТЬ 6: ГЛАВНАЯ ТОЧКА ВХОДА
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Полный пайплайн: нарезка видео → обработка с фоном → готовые shorts"
    )
    parser.add_argument("video_path", help="Путь к входному видео")
    parser.add_argument("--bg", required=True, help="Путь к фоновому видео")
    parser.add_argument("--min-len", type=float, default=CLIP_MIN_LEN, help="Минимальная длина клипа (сек)")
    parser.add_argument("--max-len", type=float, default=CLIP_MAX_LEN, help="Максимальная длина клипа (сек)")
    parser.add_argument("--no-scene-detect", action='store_true', help="Отключить детекцию сцен")
    parser.add_argument("--no-silence-detect", action='store_true', help="Отключить детекцию пауз")
    
    args = parser.parse_args()

    # Валидация входных файлов
    if not os.path.exists(args.video_path):
        print(f"❌ Входное видео не найдено: {args.video_path}")
        sys.exit(1)
    
    if not os.path.exists(args.bg):
        print(f"❌ Фоновое видео не найдено: {args.bg}")
        sys.exit(1)

    # Подготовка папок
    temp_dir = "temp/clips"
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(BG_DIR, exist_ok=True)

    print("\n" + "="*70)
    print("🎬 ВИДЕО-КОНВЕЙЕР: НАРЕЗКА → ОБРАБОТКА → ШОРТЫ")
    print("="*70 + "\n")

    # ─────── ШАГ 1: АНАЛИЗ И НАРЕЗКА ─────────
    print("📹 ШАГ 1: Анализ и нарезка видео")
    print("-" * 70)
    
    try:
        duration = get_video_duration(args.video_path)
        print(f"📊 Длительность видео: {duration:.2f} сек")
    except Exception as e:
        print(f"❌ {e}")
        sys.exit(1)

    # Детектция точек резки
    cut_points = []
    
    if not args.no_silence_detect:
        print("🔇 Детекция пауз...")
        silence_ends = detect_silences(args.video_path)
        print(f"   Обнаружено {len(silence_ends)} пауз")
        cut_points.extend(silence_ends)
    
    if not args.no_scene_detect:
        print("🎬 Детекция смены сцен...")
        scene_cuts = detect_scenes_pyscene(args.video_path)
        print(f"   Обнаружено {len(scene_cuts)} смен сцен")
        cut_points.extend(scene_cuts)

    cut_points = merge_cut_points(cut_points, [])
    print(f"📍 Всего точек резки: {len(cut_points)}\n")

    # Группировка в клипы
    clips = group_into_clips(cut_points, duration, args.min_len, args.max_len)
    print(f"✂️  Сформировано {len(clips)} клипов\n")

    # Извлечение клипов
    print("⏳ Извлечение клипов из видео...")
    extracted_count = 0
    for i, (start, end) in enumerate(tqdm(clips, desc="Нарезка", unit="клип")):
        if extract_clip(args.video_path, temp_dir, i, start, end):
            extracted_count += 1
    
    print(f"✅ Успешно извлечено: {extracted_count}/{len(clips)} клипов\n")

    if extracted_count == 0:
        print("❌ Ни один клип не был извлечён!")
        sys.exit(1)

    # ─────── ШАГ 2: ОБРАБОТКА С ФОНОМ ─────────
    print("\n" + "="*70)
    print("🎨 ШАГ 2: Обработка клипов с фоном (shorts_maker)")
    print("="*70 + "\n")

    clip_files = sorted([f for f in os.listdir(temp_dir) if f.lower().endswith(VIDEO_EXT)])
    print(f"🎞️  Клипов для обработки: {len(clip_files)}")
    print(f"🎬 Фоновое видео: {os.path.basename(args.bg)}\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Детекция GPU
    detected_codec, _ = detect_encoder()
    gpu_available = (detected_codec == 'h264_nvenc')

    cpu_slots = max(1, MAX_WORKERS - GPU_SLOTS) if gpu_available else MAX_WORKERS
    total_workers = GPU_SLOTS + cpu_slots if gpu_available else cpu_slots

    if gpu_available:
        print(f"⚡ Гибридный режим: {GPU_SLOTS} GPU + {cpu_slots} CPU потоков\n")
    else:
        print(f"��� CPU-режим: {cpu_slots} потоков\n")

    # Подготовка задач
    gpu_opts = {'preset': 'p4', 'rc': 'vbr', 'cq': 21}
    cpu_opts = {'preset': 'fast', 'crf': 21}
    block = GPU_SLOTS + cpu_slots if gpu_available else cpu_slots

    tasks = []
    for i, fname in enumerate(clip_files):
        clip_path = os.path.join(temp_dir, fname)
        if gpu_available and (i % block) < GPU_SLOTS:
            tasks.append((i + 1, args.bg, clip_path, 'h264_nvenc', gpu_opts))
        else:
            tasks.append((i + 1, args.bg, clip_path, 'libx264', cpu_opts))

    # Параллельный рендер
    results = []
    with ProcessPoolExecutor(max_workers=total_workers) as executor:
        futures = {executor.submit(render_task, t): t[0] for t in tasks}
        with tqdm(total=len(tasks), desc="Рендер shorts", unit="видео", ncols=80) as pbar:
            for future in as_completed(futures):
                try:
                    res = future.result()
                except Exception as e:
                    idx = futures[future]
                    res = f"❌ [{idx:03d}] Ошибка: {e}"
                
                results.append(res)
                pbar.update(1)

    # ─────── ИТОГИ ─────────
    print("\n" + "="*70)
    print("📊 ИТОГОВЫЙ ОТЧЁТ")
    print("="*70 + "\n")

    for res in sorted(results):
        print(res)

    ok = sum(1 for r in results if r.startswith("✅"))
    fail = len(results) - ok
    
    print(f"\n🎉 Готово: {ok} успешно, {fail} ошибок")
    print(f"📁 Файлы сохранены в: {os.path.abspath(OUTPUT_DIR)}")
    print(f"🗑️  Временные файлы: {os.path.abspath(temp_dir)}")

    # Опционально очистить временные файлы
    try:
        if ok > 0:
            cleanup = input("\nОчистить временные файлы? (y/n): ").lower() == 'y'
            if cleanup:
                shutil.rmtree(temp_dir)
                print("✅ Временные файлы удалены")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()