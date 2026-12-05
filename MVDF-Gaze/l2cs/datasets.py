import os
import re
from glob import glob
import numpy as np
import cv2


import torch
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from PIL import Image, ImageFilter


class Gaze360(Dataset):
    def __init__(self, path, root, transform, angle, binwidth, train=True):
        self.transform = transform
        self.root = root
        self.orig_list_len = 0
        self.angle = angle
        if train==False:
          angle=90
        self.binwidth=binwidth
        self.lines = []
        if isinstance(path, list):
            for i in path:
                with open(i) as f:
                    print("here")
                    line = f.readlines()
                    line.pop(0)
                    self.lines.extend(line)
        else:
            with open(path) as f:
                lines = f.readlines()
                lines.pop(0)
                self.orig_list_len = len(lines)
                for line in lines:
                    gaze2d = line.strip().split(" ")[5]
                    label = np.array(gaze2d.split(",")).astype("float")
                    if abs((label[0]*180/np.pi)) <= angle and abs((label[1]*180/np.pi)) <= angle:
                        self.lines.append(line)
                    
                        
        print("{} items removed from dataset that have an angle > {}".format(self.orig_list_len-len(self.lines), angle))

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        line = self.lines[idx]
        line = line.strip().split(" ")

        face = line[0]
        lefteye = line[1]
        righteye = line[2]
        name = line[3]
        gaze2d = line[5]
        label = np.array(gaze2d.split(",")).astype("float")
        label = torch.from_numpy(label).type(torch.FloatTensor)

        pitch = label[0]* 180 / np.pi
        yaw = label[1]* 180 / np.pi

        img = Image.open(os.path.join(self.root, face))

        # fimg = cv2.imread(os.path.join(self.root, face))
        # fimg = cv2.resize(fimg, (448, 448))/255.0
        # fimg = fimg.transpose(2, 0, 1)
        # img=torch.from_numpy(fimg).type(torch.FloatTensor)

        if self.transform:
            img = self.transform(img)        
        
        # Bin values
        bins = np.array(range(-1*self.angle, self.angle, self.binwidth))
        binned_pose = np.digitize([pitch, yaw], bins) - 1

        labels = binned_pose
        cont_labels = torch.FloatTensor([pitch, yaw])
        

        return img, labels, cont_labels, name

class Mpiigaze(Dataset): 
  def __init__(self, pathorg, root, transform, train, angle,fold=0):
    self.transform = transform
    self.root = root
    self.orig_list_len = 0
    self.lines = []
    path=pathorg.copy()
    if train==True:
      path.pop(fold)
    else:
      path=path[fold]
    if isinstance(path, list):
        for i in path:
            with open(i) as f:
                lines = f.readlines()
                lines.pop(0)
                self.orig_list_len += len(lines)
                for line in lines:
                    gaze2d = line.strip().split(" ")[7]
                    label = np.array(gaze2d.split(",")).astype("float")
                    if abs((label[0]*180/np.pi)) <= angle and abs((label[1]*180/np.pi)) <= angle:
                        self.lines.append(line)
    else:
      with open(path) as f:
        lines = f.readlines()
        lines.pop(0)
        self.orig_list_len += len(lines)
        for line in lines:
            gaze2d = line.strip().split(" ")[7]
            label = np.array(gaze2d.split(",")).astype("float")
            if abs((label[0]*180/np.pi)) <= 42 and abs((label[1]*180/np.pi)) <= 42:
                self.lines.append(line)
   
    print("{} items removed from dataset that have an angle > {}".format(self.orig_list_len-len(self.lines),angle))
        
  def __len__(self):
    return len(self.lines)

  def __getitem__(self, idx):
    line = self.lines[idx]
    line = line.strip().split(" ")

    name = line[3]
    gaze2d = line[7]
    head2d = line[8]
    lefteye = line[1]
    righteye = line[2]
    face = line[0]

    label = np.array(gaze2d.split(",")).astype("float")
    label = torch.from_numpy(label).type(torch.FloatTensor)


    pitch = label[0]* 180 / np.pi
    yaw = label[1]* 180 / np.pi

    img = Image.open(os.path.join(self.root, face))

    # fimg = cv2.imread(os.path.join(self.root, face))
    # fimg = cv2.resize(fimg, (448, 448))/255.0
    # fimg = fimg.transpose(2, 0, 1)
    # img=torch.from_numpy(fimg).type(torch.FloatTensor)
    
    if self.transform:
        img = self.transform(img)        
    
    # Bin values
    bins = np.array(range(-42, 42,3))
    binned_pose = np.digitize([pitch, yaw], bins) - 1

    labels = binned_pose
    cont_labels = torch.FloatTensor([pitch, yaw])


    return img, labels, cont_labels, name


class GazeCapture(Dataset):
    """GazeCapture (iTracker layout): Label/<split>/*.label plus Image/<subject>/face.

    Label columns (space separated, header line skipped): face, lefteye, righteye,
    grid, Xcam,Ycam (degrees), Xdot,Ydot, device. Only face and gaze are used; there
    is no name column, so the face path doubles as the sample id -- adjust FACE_IDX /
    GAZE_IDX if the field layout differs.
    """

    FACE_IDX = 0
    GAZE_IDX = 4

    def __init__(self, label_dir, image_root, transform, angle, binwidth, split='train'):
        self.transform = transform
        self.image_root = image_root
        self.angle = angle
        self.binwidth = binwidth
        self.split = split
        self.orig_list_len = 0
        self.lines = []

        # label_dir may be the Label root (with train/val/test) or one split dir
        split_dir = os.path.join(label_dir, split) \
            if os.path.isdir(os.path.join(label_dir, split)) else label_dir

        label_files = sorted(glob(os.path.join(split_dir, '*.label')))
        if len(label_files) == 0:
            raise FileNotFoundError(
                "No .label files found under '{}' (split='{}'). "
                "Please check --gclabel_dir.".format(split_dir, split))

        for label_file in label_files:
            with open(label_file) as f:
                lines = f.readlines()
            if len(lines) > 0:
                lines.pop(0)  # skip header, as in Gaze360 / Mpiigaze
            self.orig_list_len += len(lines)
            for line in lines:
                gaze2d = line.strip().split(" ")[self.GAZE_IDX]
                label = np.array(gaze2d.split(",")).astype("float")
                # Xcam,Ycam are already camera-frame angles in degrees
                pitch = label[0]
                yaw = label[1]
                # Strict '<' keeps boundary angles out of the illegal bin
                if abs(pitch) < angle and abs(yaw) < angle:
                    self.lines.append(line)

        print("{} items removed from dataset that have an angle >= {}".format(
            self.orig_list_len - len(self.lines), angle))

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        line = self.lines[idx]
        line = line.strip().split(" ")

        face = line[self.FACE_IDX]
        name = face  # no name column: the face path is the sample id
        gaze2d = line[self.GAZE_IDX]

        label = np.array(gaze2d.split(",")).astype("float")
        label = torch.from_numpy(label).type(torch.FloatTensor)

        # Degrees already, no radian conversion
        pitch = label[0]
        yaw = label[1]

        img = Image.open(os.path.join(self.image_root, face)).convert('RGB')

        if self.transform:
            img = self.transform(img)

        # Bin values
        bins = np.array(range(-1 * self.angle, self.angle, self.binwidth))
        binned_pose = np.digitize([pitch, yaw], bins) - 1

        labels = binned_pose
        cont_labels = torch.FloatTensor([pitch, yaw])

        return img, labels, cont_labels, name


class EyeDiap(Dataset):
    """EYEDIAP (preprocessed iTracker layout): Label/p*.label plus Image/p*/face.

    Label columns (space separated, header line skipped): face, lefteye, righteye,
    metapath, 3DGaze, 3DHead, 2DGaze (radians), 2DHead, Rvec, Svec, GazeOrigin.
    Only face, metapath and 2DGaze are used. A metapath looks like 1_A_CS_M_1,
    i.e. subject_camera_target(CS/DS/FT)_gender_frame.
    """

    FACE_IDX = 0
    NAME_IDX = 3
    GAZE_IDX = 6

    def __init__(self, label_dir, image_root, transform, angle, binwidth,
                 subjects=None, sessions='all', augment=False):
        self.transform = transform
        self.image_root = image_root
        self.angle = angle
        self.binwidth = binwidth
        self.sessions = sessions
        self.augment = augment
        self.orig_list_len = 0
        self.lines = []

        wanted = self._session_tags(sessions)  # None means no session filter

        label_files = glob(os.path.join(label_dir, '*.label'))
        label_files.sort(key=self._label_sort_key)
        if len(label_files) == 0:
            raise FileNotFoundError("No .label files under '{}'".format(label_dir))

        subject_set = None if subjects is None else set(int(s) for s in subjects)

        for label_file in label_files:
            subj = self._label_subject(label_file)
            if subject_set is not None and subj not in subject_set:
                continue
            with open(label_file) as f:
                lines = f.readlines()
            if len(lines) > 0:
                lines.pop(0)
            self.orig_list_len += len(lines)
            for line in lines:
                fields = line.strip().split(" ")
                name = fields[self.NAME_IDX]
                if wanted is not None:
                    tag = name.split('_')[2].lower()
                    if tag not in wanted:
                        continue
                gaze2d = fields[self.GAZE_IDX]
                label = np.array(gaze2d.split(",")).astype("float")
                pitch = label[0] * 180 / np.pi
                yaw = label[1] * 180 / np.pi
                # Strict '<' keeps boundary angles out of the illegal bin
                if abs(pitch) < angle and abs(yaw) < angle:
                    self.lines.append(line)

        print("{} items removed (angle >= {} or session filter '{}'); "
              "{} items kept".format(
                  self.orig_list_len - len(self.lines), self.angle,
                  self.sessions, len(self.lines)))

    @staticmethod
    def _label_sort_key(path):
        return EyeDiap._label_subject(path)

    @staticmethod
    def _label_subject(path):
        m = re.search(r'p(\d+)\.label', os.path.basename(path))
        return int(m.group(1)) if m else 0

    @staticmethod
    def _session_tags(sessions):
        if sessions is None or sessions.lower() == 'all':
            return None
        return set(t.strip().lower() for t in sessions.split(',') if t.strip())

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        line = self.lines[idx].strip().split(" ")

        face = line[self.FACE_IDX]
        name = line[self.NAME_IDX]
        gaze2d = line[self.GAZE_IDX]

        label = np.array(gaze2d.split(",")).astype("float")
        label = torch.from_numpy(label).type(torch.FloatTensor)

        pitch = label[0] * 180 / np.pi
        yaw = label[1] * 180 / np.pi

        img = Image.open(os.path.join(self.image_root, face)).convert('RGB')

        # Horizontal flip: mirror the image and negate yaw (pitch unchanged)
        if getattr(self, 'augment', False) and np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            yaw = -yaw

        if self.transform:
            img = self.transform(img)

        # Bin values
        bins = np.array(range(-1 * self.angle, self.angle, self.binwidth))
        binned_pose = np.digitize([pitch, yaw], bins) - 1

        labels = binned_pose
        cont_labels = torch.FloatTensor([pitch, yaw])

        return img, labels, cont_labels, name



