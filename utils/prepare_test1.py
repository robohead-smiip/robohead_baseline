"""Crop Test1 AEC recordings using the published WAV boundaries."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf


def prepare(source, crop_file, output):
    recordings = {}
    for path in sorted((source / 'Audio_AEC').glob('*.wav')):
        match = re.fullmatch(r'(S\d{3})(?:_([0-5]))?', path.stem)
        if not match:
            raise ValueError(f'Unexpected recording name: {path.name}')
        uid, channel = match.groups()
        recordings.setdefault(uid, {})[channel] = path

    with crop_file.open(encoding='utf-8', newline='') as stream:
        crops = list(csv.DictReader(stream, delimiter='\t'))
    ids = [row['session_id'] for row in crops]
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(recordings):
        raise ValueError('Test1 crop IDs must match the AEC recordings exactly')

    jobs = []
    for row in crops:
        uid = row['session_id']
        channels = recordings[uid]
        if set(channels) == {None}:
            paths = [channels[None]]
        elif set(channels) == set('012345'):
            paths = [channels[str(i)] for i in range(6)]
        else:
            raise ValueError(f'{uid}: expected one six-channel WAV or six mono WAVs')
        infos = [sf.info(path) for path in paths]
        expected_channels = 6 if len(paths) == 1 else 1
        if any(
            info.samplerate != 16000 or info.subtype != 'PCM_16'
            or info.channels != expected_channels or info.frames != infos[0].frames
            for info in infos
        ):
            raise ValueError(f'{uid}: expected synchronized 16 kHz PCM16 audio')
        start, end = float(row['source_start']), float(row['source_end'])
        if not 0 <= start < end <= infos[0].frames / 16000:
            raise ValueError(f'{uid}: invalid source bounds')
        first, last = round(start * 16000), round(end * 16000)
        if first == last:
            raise ValueError(f'{uid}: empty crop')
        jobs.append((uid, paths, first, last))

    (output / 'audio').mkdir(parents=True, exist_ok=True)
    rows = []
    for uid, paths, first, last in jobs:
        blocks = [sf.read(path, start=first, stop=last, dtype='int16', always_2d=True)[0] for path in paths]
        audio = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
        if len(audio) != last - first:
            raise ValueError(f'{uid}: incomplete recording')
        target = Path('audio') / f'{uid}.wav'
        sf.write(output / target, audio, 16000, subtype='PCM_16')
        rows.append(dict(id=uid, audio_filepath=str(target), audio_duration_sec=len(audio) / 16000,
                         evaluation_unit='session', source_start=first / 16000, source_end=last / 16000))
    with (output / 'sessions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} Test1 sessions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--crop-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.split_dir, args.crop_file, args.output_dir)
