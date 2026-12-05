import os
import math
import argparse
from glob import glob
from PIL import Image


def parse_args():
    ap = argparse.ArgumentParser(description='Pre-flight check for GazeCapture style dataset.')
    ap.add_argument('/home/wzw/gaze-dataset/GazeCapture/Label', required=True,
                    help='Label root dir (holding train/val/test), or a split dir such as Label/train')
    ap.add_argument('/home/wzw/gaze-dataset/GazeCapture/Image', required=True, help='Image dir (holding 00002/face etc.)')
    ap.add_argument('--split', default='train')
    return ap.parse_args()


def main():
    args = parse_args()

    split_dir = os.path.join(args.label_dir, args.split) \
        if os.path.isdir(os.path.join(args.label_dir, args.split)) else args.label_dir

    files = sorted(glob(os.path.join(split_dir, '*.label')))
    assert files, "No .label files under '{}'".format(split_dir)
    print('[1] Found {} label file(s) under: {}'.format(len(files), split_dir))
    print('    first file:', os.path.basename(files[0]))

    with open(files[0]) as f:
        lines = f.readlines()
    assert len(lines) >= 2, "Label file has no data row (need header + at least 1 row)."

    print('\n[2] Header row (skipped during training):\n    ', lines[0].strip())

    sample = lines[1].strip()
    fields = sample.split(' ')
    print('\n[3] First data row has {} fields:'.format(len(fields)))
    for i, v in enumerate(fields):
        tag = ''
        if i == 0:
            tag = '   <-- assumed FACE (path relative to Image)'
        elif i == 3:
            tag = '   <-- assumed NAME'
        elif i == 5:
            tag = '   <-- assumed GAZE "pitch,yaw" (radians)'
        print('    [{}] {}{}'.format(i, v, tag))

    # parse with the default field assumptions
    face = fields[0]
    name = fields[3]
    gaze = fields[5]
    pitch_r, yaw_r = [float(x) for x in gaze.split(',')]
    print('\n[4] Gaze parsed (radians): pitch={:.5f} yaw={:.5f}'.format(pitch_r, yaw_r))
    print('    converted to degrees:    pitch={:.3f} yaw={:.3f}'.format(
        pitch_r * 180 / math.pi, yaw_r * 180 / math.pi))
    print('    (if the degree values look sane the labels are radians; if they are absurdly large they are probably already degrees)')

    img_path = os.path.join(args.image_dir, face)
    exists = os.path.exists(img_path)
    print('\n[5] Image path: {}'.format(img_path))
    print('    exists:', exists)
    if exists:
        im = Image.open(img_path)
        print('    opened OK, mode={}, size={}'.format(im.mode, im.size))
    else:
        print('    !! Cannot open image. Check that face field is relative to Image dir.')

    print('\n================ RESULT ================')
    ok_deg = abs(pitch_r) < math.pi and abs(yaw_r) < math.pi
    if exists and ok_deg:
        print('PASS: the face field opens an image and gaze looks like radians. You can run:')
        print('  python train_gazecapture.py --dataset gazecapture '
              '--gcimage_dir <Image> --gclabel_dir <Label> --gpu 1')
    else:
        print('CHECK NEEDED: if the field positions are off, fix FACE_IDX/NAME_IDX/GAZE_IDX in datasets.py; '
              'if the labels are already degrees, drop the *180/pi.')


if __name__ == '__main__':
    main()
