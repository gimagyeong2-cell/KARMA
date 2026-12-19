
import sys
import numpy as np
import configparser
from pathlib import Path

# NumPy 호환성 처리
for name, value in {
    'float': float,
    'int': int,
    'bool': bool
}.items():
    if name not in np.__dict__:
        setattr(np, name, value)

sys.path.insert(
    0, '/content/DiffMOT/external/TrackEval'
)

import trackeval

root = Path('/content/KARMA_data')
gt = root / 'datasets/val/val'

seq_info = {}

for seq in sorted(gt.glob('v_*')):
    if not seq.is_dir():
        continue

    ini = configparser.ConfigParser()
    ini.read(seq / 'seqinfo.ini')

    seq_info[seq.name] = ini.getint(
        'Sequence', 'seqLength'
    )

assert len(seq_info) == 45
assert sum(seq_info.values()) == 26970

# 평가 설정
eval_config = trackeval.Evaluator.get_default_eval_config()

eval_config.update({
    'USE_PARALLEL': False,
    'PRINT_RESULTS': True,
    'PRINT_ONLY_COMBINED': True,
    'PRINT_CONFIG': False,
    'OUTPUT_SUMMARY': True,
    'OUTPUT_DETAILED': True,
    'PLOT_CURVES': False,
    'BREAK_ON_ERROR': True
})

# 데이터셋 설정
dataset_config = (
    trackeval.datasets.MotChallenge2DBox
    .get_default_dataset_config()
)

dataset_config.update({
    'GT_FOLDER': str(gt),
    'TRACKERS_FOLDER': str(root / 'results'),
    'OUTPUT_FOLDER': str(root / 'evaluation'),
    'TRACKERS_TO_EVAL': ['sportsmot_yolox_x'],
    'TRACKER_SUB_FOLDER': '',
    'SKIP_SPLIT_FOL': True,
    'BENCHMARK': 'SportsMOT',
    'SPLIT_TO_EVAL': 'val',
    'SEQ_INFO': seq_info,
    'CLASSES_TO_EVAL': ['pedestrian'],
    'DO_PREPROC': False,
    'PRINT_CONFIG': False
})

evaluator = trackeval.Evaluator(eval_config)

dataset = trackeval.datasets.MotChallenge2DBox(
    dataset_config
)

metrics = [
    trackeval.metrics.HOTA(),
    trackeval.metrics.CLEAR(),
    trackeval.metrics.Identity()
]

print('===== SportsMOT Evaluation Start =====')

output_res, output_msg = evaluator.evaluate(
    [dataset], metrics
)

print('===== Evaluation Finished =====')
print(output_msg)
