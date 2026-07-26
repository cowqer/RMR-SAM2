import sys
import os
import os.path
import cv2
import numpy as np
import copy

from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import random
import time
from tqdm import tqdm

from .get_weak_anns import transform_anns

IMG_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm']


def is_image_file(filename):
    filename_lower = filename.lower()
    return any(filename_lower.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(split=0, data_root=None, data_list=None, sub_list=None, filter_intersection=False):
    assert split in [0, 1, 2, 3]
    if not os.path.isfile(data_list):
        raise (RuntimeError("Image list file do not exist: " + data_list + "\n"))

    # Shaban uses these lines to remove small objects:
    # if util.change_coordinates(mask, 32.0, 0.0).sum() > 2:
    #    filtered_item.append(item)
    # which means the mask will be downsampled to 1/32 of the original size and the valid area should be larger than 2, 
    # therefore the area in original size should be accordingly larger than 2 * 32 * 32 
       
    image_label_list = []
    list_read = open(data_list).readlines()
    print("Processing data...".format(sub_list))
    sub_class_file_list = {}
    for sub_c in sub_list:
        sub_class_file_list[sub_c] = []

    for l_idx in tqdm(range(len(list_read))):
        line = list_read[l_idx]
        line = line.strip()
        line_split = line.split(' ')
        image_name = os.path.join(data_root, line_split[0])
        label_name = os.path.join(data_root, line_split[1])
        item = (image_name, label_name)
        label = cv2.imread(label_name, cv2.IMREAD_GRAYSCALE)

        # label = label + 1
        
        label_class = np.unique(label).tolist()
        # print("lable_class: ", label_class)
        if 0 in label_class:
            label_class.remove(0)
        if 255 in label_class:
            label_class.remove(255)

        new_label_class = []

        if filter_intersection:  # filter images containing objects of novel categories during meta-training
            if set(label_class).issubset(set(sub_list)):
                for c in label_class:
                    if c in sub_list:
                        tmp_label = np.zeros_like(label)
                        target_pix = np.where(label == c)
                        tmp_label[target_pix[0], target_pix[1]] = 1
                        if tmp_label.sum() >= 2 * 32 * 32:
                            new_label_class.append(c)
        else:
            for c in label_class:
                if c in sub_list:
                    tmp_label = np.zeros_like(label)
                    target_pix = np.where(label == c)
                    tmp_label[target_pix[0], target_pix[1]] = 1
                    if tmp_label.sum() >= 2 * 32 * 32:
                        new_label_class.append(c)

        label_class = new_label_class

        if len(label_class) > 0:
            image_label_list.append(item)
            for c in label_class:
                if c in sub_list:
                    sub_class_file_list[c].append(item)

    print("Checking image&label pair {} list done! ".format(split))
    return image_label_list, sub_class_file_list


class SemData(Dataset):
    def __init__(self, split=3, shot=1, data_root=None, base_data_root=None, data_list=None, data_set=None,
                 use_split_coco=False,
                 transform=None, transform_tri=None, mode='train', ann_type='mask',
                 ft_transform=None, ft_aug_size=None):

        assert mode in ['train', 'val', 'test' , 'demo', 'finetune']
        assert data_set in ['pascal', 'coco','isaid','dlrsdmining']
        assert split in [0, 1, 2, 3]

        self.split = split
        self.shot = shot
        self.data_root = data_root
        self.base_data_root = base_data_root
        self.data_list = data_list
        self.data_set = data_set
        self.use_split_coco = use_split_coco
        
        if mode == 'finetune':
            assert ft_transform is not None
            assert ft_aug_size is not None
            
        if data_set == 'isaid':
            self.num_classes = 15  # 按你数据集
        elif data_set == 'pascal':
            self.num_classes = 20
        elif data_set == 'coco':
            self.num_classes = 80
        elif data_set == 'dlrsdmining':
            self.num_classes = 18
        

        self.mode = mode
        self.split = split
        self.shot = shot
        self.data_root = data_root
        self.base_data_root = base_data_root
        self.ann_type = ann_type

        if data_set == 'isaid':
            self.class_list = list(range(1, 16))
            if self.split == 2:
                self.sub_list = list(range(1, 11))
                self.sub_val_list = list(range(11, 16))
            elif self.split == 1:
                self.sub_list = list(range(1, 6)) + list(range(11, 16))
                self.sub_val_list = list(range(6, 11))
            elif self.split == 0:
                self.sub_list = list(range(6, 11)) + list(range(11, 16))
                self.sub_val_list = list(range(1, 6)) 
                
        elif data_set == 'dlrsdmining':
            self.class_list = list(range(1, 19))
            if self.split == 2:
                self.sub_list = list(range(1, 13))
                self.sub_val_list = list(range(13, 19))
            elif self.split == 1:
                self.sub_list = list(range(1, 7)) + list(range(13, 19))
                self.sub_val_list = list(range(7, 13))
            elif self.split == 0:
                self.sub_list = list(range(7, 13)) + list(range(13, 19))
                self.sub_val_list = list(range(1, 7))
                
        elif data_set == 'pascal':
            self.class_list = list(range(1, 21))  # [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
            if self.split == 3:
                self.sub_list = list(range(1, 16))  # [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
                self.sub_val_list = list(range(16, 21))  # [16,17,18,19,20]
            elif self.split == 2:
                self.sub_list = list(range(1, 11)) + list(range(16, 21))  # [1,2,3,4,5,6,7,8,9,10,16,17,18,19,20]
                self.sub_val_list = list(range(11, 16))  # [11,12,13,14,15]
            elif self.split == 1:
                self.sub_list = list(range(1, 6)) + list(range(11, 21))  # [1,2,3,4,5,11,12,13,14,15,16,17,18,19,20]
                self.sub_val_list = list(range(6, 11))  # [6,7,8,9,10]
            elif self.split == 0:
                self.sub_list = list(range(6, 21))  # [6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
                self.sub_val_list = list(range(1, 6))  # [1,2,3,4,5]

        elif data_set == 'coco':
            if use_split_coco:
                print('INFO: using SPLIT COCO (FWB)')
                self.class_list = list(range(1, 81))
                if self.split == 3:
                    self.sub_val_list = list(range(4, 81, 4))
                    self.sub_list = list(set(self.class_list) - set(self.sub_val_list))
                elif self.split == 2:
                    self.sub_val_list = list(range(3, 80, 4))
                    self.sub_list = list(set(self.class_list) - set(self.sub_val_list))
                elif self.split == 1:
                    self.sub_val_list = list(range(2, 79, 4))
                    self.sub_list = list(set(self.class_list) - set(self.sub_val_list))
                elif self.split == 0:
                    self.sub_val_list = list(range(1, 78, 4))
                    self.sub_list = list(set(self.class_list) - set(self.sub_val_list))
            else:
                print('INFO: using COCO (PANet)')
                self.class_list = list(range(1, 81))
                if self.split == 3:
                    self.sub_list = list(range(1, 61))
                    self.sub_val_list = list(range(61, 81))
                elif self.split == 2:
                    self.sub_list = list(range(1, 41)) + list(range(61, 81))
                    self.sub_val_list = list(range(41, 61))
                elif self.split == 1:
                    self.sub_list = list(range(1, 21)) + list(range(41, 81))
                    self.sub_val_list = list(range(21, 41))
                elif self.split == 0:
                    self.sub_list = list(range(21, 81))
                    self.sub_val_list = list(range(1, 21))

        print('sub_list: ', self.sub_list)
        print('sub_val_list: ', self.sub_val_list)

        # @@@ For convenience, we skip the step of building datasets and instead use the pre-generated lists @@@
        # if self.mode == 'train':
        #     self.data_list, self.sub_class_file_list = make_dataset(split, data_root, data_list, self.sub_list, False)
        #     assert len(self.sub_class_file_list.keys()) == len(self.sub_list)
        # elif self.mode == 'val' or self.mode == 'demo' or self.mode == 'finetune':
        #     self.data_list, self.sub_class_file_list = make_dataset(split, data_root, data_list, self.sub_val_list, False)
        #     assert len(self.sub_class_file_list.keys()) == len(self.sub_val_list) 

        mode = 'train' if self.mode == 'train' else 'test' if self.mode == 'test' else 'val'
        if self.mode != 'test':
            fss_list_root = './lists/{}/fss_list/{}/'.format(data_set, mode)
            fss_data_list_path = fss_list_root + 'data_list_{}.txt'.format(split)
            fss_sub_class_file_list_path = fss_list_root + 'sub_class_file_list_{}.txt'.format(split)
        else:
            fss_list_root = './lists/{}/fss_list/val/'.format(data_set)
            fss_data_list_path = fss_list_root + 'data_list_{}.txt'.format(split)
            fss_sub_class_file_list_path = fss_list_root + 'sub_class_file_list_{}.txt'.format(split)


        # with open(fss_data_list_path, 'w') as f:
        #     for item in self.data_list:
        #         img, label = item
        #         f.write(img + ' ')
        #         f.write(label + '\n')
        # print("Data List Saved!")
        # print(os.path.getsize(fss_data_list_path), "bytes")
        # with open(fss_sub_class_file_list_path, 'w') as f:
        #     f.write(str(self.sub_class_file_list))

        # Read FSS Data
        with open(fss_data_list_path, 'r') as f:
            f_str = f.readlines()
        self.data_list = []
        for line in f_str:
            img, mask = line.split(' ')
            self.data_list.append((img, mask.strip()))

        with open(fss_sub_class_file_list_path, 'r') as f:
            f_str = f.read()
        self.sub_class_file_list = eval(f_str)

        self.transform = transform
        self.transform_tri = transform_tri
        self.ft_transform = ft_transform
        self.ft_aug_size = ft_aug_size
        
        # --- 新增：加载固定 Episode 列表 ---
        self.fixed_episodes = None
        print(f"INFO: mode {self.mode}, looking for fixed episode list at {fss_list_root}...")
        if self.mode == 'test':
            # 路径可以根据你的实际生成位置调整
            fixed_list_path = os.path.join(fss_list_root, f'{shot}val_fixed_episodes_fold{split}_transformed.txt') if data_set == 'isaid' else os.path.join(fss_list_root, f'{shot}val_fixed_episodes_{split}.txt')
            print(f"INFO: Looking for fixed episode list at {fixed_list_path}...")
            if os.path.exists(fixed_list_path):
                print(f"INFO: Loading fixed episodes from {fixed_list_path}")
                with open(fixed_list_path, 'r') as f:
                    # 假设格式是: class_id|query_img_path|query_label_path|support_img_path_1,support_label_path_1|...
                    self.fixed_episodes = [line.strip().split('|') for line in f.readlines()]

    def __len__(self):

    #     return len(self.data_list)  # 调用内置len()函数返回self.data_list的长度
        if self.mode == 'test' and self.fixed_episodes is not None:
            # print(f"INFO: Using fixed episodes for testing, total episodes: {len(self.fixed_episodes)}")
            return len(self.fixed_episodes)
        return len(self.data_list)
    
    # def __getitem__(self, index):
        
    #     if self.mode == 'val' and self.fixed_episodes is not None:
    #         idx = index % len(self.fixed_episodes)
    #         line_data = self.fixed_episodes[idx]
            
    #         # line_data[0]: 类别像素值 (例如 15)
    #         class_chosen = int(line_data[0])
            
    #         # line_data[1] & [2]: Query 相对路径 -> 拼成全路径
    #         image_path = os.path.join(self.data_root, line_data[1])
    #         label_path = os.path.join(self.data_root, line_data[2])
            
    #         # line_data[3]: Support 数据 (例如 "img_path,lab_path")
    #         # 如果是 1-shot，直接 split(',')
    #         support_pairs = line_data[3].split(';') # 拿第一个分号前面的
    #         first_pair = support_pairs[0].split(',') 
            
    #         support_image_path_list = [os.path.join(self.data_root, first_pair[0])]
    #         support_label_path_list = [os.path.join(self.data_root, first_pair[1])]
            
    #         # 如果是多 shot，按照你存储的逻辑继续解析...
    #     else:
    #         image_path, label_path = self.data_list[index]
    #         image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    #         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    #         image = np.float32(image)
    #         label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

    #         # print("label", label)
    #         # label = label 
    #         # print("label+1", label)
            
    #         if image.shape[0] != label.shape[0] or image.shape[1] != label.shape[1]:
    #             raise (RuntimeError("Query Image & label shape mismatch: " + image_path + " " + label_path + "\n"))
    #         label_class = np.unique(label).tolist() #  获取标签中的唯一类别值
    #         # if 2 in label_class:
    #         #     print("Found pixel value 2 in label!")
    #         if 0 in label_class:
    #             label_class.remove(0)
    #         if 255 in label_class:
    #             label_class.remove(255)
    #         new_label_class = []
            
    #         # print("label_class: ", label_class)
            
    #         for c in label_class:
    #             if c in self.sub_val_list:
    #                 if self.mode == 'val' or self.mode == 'demo' or self.mode == 'finetune':
    #                     new_label_class.append(c)
    #             if c in self.sub_list:
    #                 if self.mode == 'train':
    #                     new_label_class.append(c)
    #         label_class = new_label_class
            
    #         assert len(label_class) > 0

    #         class_chosen = label_class[random.randint(1, len(label_class)) - 1]
    #         target_pix = np.where(label == class_chosen)
    #         ignore_pix = np.where(label == 255)
    #         label[:, :] = 0
    #         if target_pix[0].shape[0] > 0:
    #             label[target_pix[0], target_pix[1]] = 1
    #         label[ignore_pix[0], ignore_pix[1]] = 255

    #         file_class_chosen = self.sub_class_file_list[class_chosen]
    #         num_file = len(file_class_chosen)
    #         # print("num_file: ", num_file)
    #         support_image_path_list = []
    #         support_label_path_list = []
    #         support_idx_list = []
    #         for k in range(self.shot):
    #             support_idx = random.randint(1, num_file) - 1
    #             support_image_path = image_path
    #             support_label_path = label_path
    #             while ((
    #                         support_image_path == image_path and support_label_path == label_path) or support_idx in support_idx_list):
    #                 support_idx = random.randint(1, num_file) - 1
    #                 support_image_path, support_label_path = file_class_chosen[support_idx]
    #             support_idx_list.append(support_idx)
    #             support_image_path_list.append(support_image_path)
    #             support_label_path_list.append(support_label_path)

    #         support_image_list_ori = []
    #         support_label_list_ori = []
    #         support_label_list_ori_mask = []
    #         subcls_list = []
    #         if self.mode == 'train':
    #             subcls_list.append(self.sub_list.index(class_chosen))
    #         else:
    #             subcls_list.append(self.sub_val_list.index(class_chosen))
    #         for k in range(self.shot):
    #             support_image_path = support_image_path_list[k]
    #             support_label_path = support_label_path_list[k]
    #             support_image = cv2.imread(support_image_path, cv2.IMREAD_COLOR)
    #             support_image = cv2.cvtColor(support_image, cv2.COLOR_BGR2RGB)
    #             support_image = np.float32(support_image)
    #             support_label = cv2.imread(support_label_path, cv2.IMREAD_GRAYSCALE)
    #             target_pix = np.where(support_label == class_chosen)
    #             ignore_pix = np.where(support_label == 255)
    #             support_label[:, :] = 0
    #             support_label[target_pix[0], target_pix[1]] = 1

    #             support_label, support_label_mask = transform_anns(support_label, self.ann_type)  # mask/bbox
    #             support_label[ignore_pix[0], ignore_pix[1]] = 255
    #             support_label_mask[ignore_pix[0], ignore_pix[1]] = 255
    #             if support_image.shape[0] != support_label.shape[0] or support_image.shape[1] != support_label.shape[1]:
    #                 raise (RuntimeError(
    #                     "Support Image & label shape mismatch: " + support_image_path + " " + support_label_path + "\n"))
    #             support_image_list_ori.append(support_image)
    #             support_label_list_ori.append(support_label)
    #             support_label_list_ori_mask.append(support_label_mask)
    #         assert len(support_label_list_ori) == self.shot and len(support_image_list_ori) == self.shot

    #         raw_image = image.copy()
    #         raw_label = label.copy()
    #         support_image_list = [[] for _ in range(self.shot)]
    #         support_label_list = [[] for _ in range(self.shot)]
    #         if self.transform is not None:
    #             image, label = self.transform(image, label)
    #             for k in range(self.shot):
    #                 support_image_list[k], support_label_list[k] = self.transform(support_image_list_ori[k],
    #                                                                             support_label_list_ori[k])

    #         s_xs = support_image_list
    #         s_ys = support_label_list
    #         s_x = s_xs[0].unsqueeze(0)
    #         for i in range(1, self.shot):
    #             s_x = torch.cat([s_xs[i].unsqueeze(0), s_x], 0)
    #         s_y = s_ys[0].unsqueeze(0)
    #         for i in range(1, self.shot):
    #             s_y = torch.cat([s_ys[i].unsqueeze(0), s_y], 0)

    #         # Return
    #         if self.mode == 'train':
    #             return image, label, s_x, s_y, subcls_list
    #         elif self.mode == 'val':
    #             return image, label, s_x, s_y, subcls_list, raw_label
    def __getitem__(self, index):
        # 初始化变量，确保不会出现变量未定义的情况
        image_path, label_path = None, None
        class_chosen = None
        support_image_path_list = []
        support_label_path_list = []

        # ==========================================
        # 1. 确定采样逻辑 (固定列表 vs 随机采样)
        # ==========================================
        is_fixed_success = False
        if self.mode == 'test' and self.fixed_episodes is not None:
            try:
                idx = index % len(self.fixed_episodes)
                line_data = self.fixed_episodes[idx]
                
                # 解析：类别|Q图|Q标|S图1,S标1;S图2,S标2...
                class_chosen = int(line_data[0])
                # 注意：这里一定要拼接 data_root
                image_path = os.path.join(self.data_root, line_data[1].strip())
                label_path = os.path.join(self.data_root, line_data[2].strip())
                
                # 解析 Support
                support_pairs = line_data[3].split(';')
                for k in range(self.shot):
                    # 循环取，防止 shot 不匹配
                    pair = support_pairs[k % len(support_pairs)].split(',')
                    support_image_path_list.append(os.path.join(self.data_root, pair[0].strip()))
                    support_label_path_list.append(os.path.join(self.data_root, pair[1].strip()))
                
                is_fixed_success = True
            except Exception as e:
                # 如果解析固定列表失败，打印警告并降级到随机采样
                print(f"\n[Warning] Fixed list parse error at index {index}: {e}")
                is_fixed_success = False

        if not is_fixed_success:
            # --- 原始随机逻辑 ---
            image_path, label_path = self.data_list[index]
            # 这里需要读取 label 来确定图中包含哪些类
            tmp_label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            if tmp_label is None: raise FileNotFoundError(f"Label not found: {label_path}")
            
            label_class = np.unique(tmp_label).tolist()
            if 0 in label_class: label_class.remove(0)
            if 255 in label_class: label_class.remove(255)

            new_label_class = []
            for c in label_class:
                if c in self.sub_val_list and (self.mode in ['val', 'demo', 'finetune']):
                    new_label_class.append(c)
                if c in self.sub_list and self.mode == 'train':
                    new_label_class.append(c)
            
            if len(new_label_class) == 0:
                # 如果图中没找到有效类，递归取下一个索引，防止返回 None
                return self.__getitem__((index + 1) % len(self.data_list))
            
            class_chosen = new_label_class[random.randint(1, len(new_label_class)) - 1]

            # 随机采样 Support
            file_class_chosen = self.sub_class_file_list[class_chosen]
            num_file = len(file_class_chosen)
            support_idx_list = []
            for k in range(self.shot):
                support_idx = random.randint(1, num_file) - 1
                while ((file_class_chosen[support_idx][0] == image_path) or support_idx in support_idx_list):
                    support_idx = random.randint(1, num_file) - 1
                support_idx_list.append(support_idx)
                support_image_path_list.append(file_class_chosen[support_idx][0])
                support_label_path_list.append(file_class_chosen[support_idx][1])
        
        query_id = os.path.splitext(os.path.basename(image_path))[0]
        # ==========================================
        # 2. 读取文件并处理 (此阶段必须确保 path 不为 None)
        # ==========================================
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        
        # 【关键检查】如果读取失败，抛出错误而不是返回 None
        if image is None: raise FileNotFoundError(f"Image read FAILED: {image_path}")
        if label is None: raise FileNotFoundError(f"Label read FAILED: {label_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = np.float32(image)

        # 构造前景 Binary Mask
        target_pix = np.where(label == class_chosen)
        ignore_pix = np.where(label == 255)
        label[:, :] = 0
        if target_pix[0].shape[0] > 0:
            label[target_pix[0], target_pix[1]] = 1
        label[ignore_pix[0], ignore_pix[1]] = 255

        # 处理 Support Set
        support_image_list_ori = []
        support_label_list_ori = []
        for k in range(self.shot):
            s_img = cv2.imread(support_image_path_list[k], cv2.IMREAD_COLOR)
            s_lab = cv2.imread(support_label_path_list[k], cv2.IMREAD_GRAYSCALE)
            
            if s_img is None or s_lab is None:
                raise FileNotFoundError(f"Support file FAILED: {support_image_path_list[k]}")

            s_img = cv2.cvtColor(s_img, cv2.COLOR_BGR2RGB)
            s_img = np.float32(s_img)
            
            s_target_pix = np.where(s_lab == class_chosen)
            s_ignore_pix = np.where(s_lab == 255)
            s_lab[:, :] = 0
            s_lab[s_target_pix[0], s_target_pix[1]] = 1
            
            # 这里调用你原有的 transform_anns
            from .get_weak_anns import transform_anns
            s_lab, _ = transform_anns(s_lab, self.ann_type)
            s_lab[s_ignore_pix[0], s_ignore_pix[1]] = 255
            
            support_image_list_ori.append(s_img)
            support_label_list_ori.append(s_lab)

        # 数据增强 Transform
        raw_label = label.copy()
        support_image_list = [[] for _ in range(self.shot)]
        support_label_list = [[] for _ in range(self.shot)]
        if self.transform is not None:
            image, label = self.transform(image, label)
            for k in range(self.shot):
                support_image_list[k], support_label_list[k] = self.transform(
                    support_image_list_ori[k], support_label_list_ori[k])

        # 堆叠 Tensor
        s_x = torch.stack(support_image_list, dim=0) # [Shot, C, H, W]
        s_y = torch.stack(support_label_list, dim=0) # [Shot, H, W]
        
        subcls_list = []
        if self.mode == 'train':
            subcls_list.append(self.sub_list.index(class_chosen))
        else:
            subcls_list.append(self.sub_val_list.index(class_chosen))

        # ==========================================
        # 3. 最终返回 (确保所有路径都有 Return)
        # ==========================================
        if self.mode == 'train':
            return image, label, s_x, s_y, subcls_list, query_id
        else:
            # 验证模式必须返回 6 个值
            return image, label, s_x, s_y, subcls_list, raw_label, query_id