import os
import time
import cv2
import numpy as np
import argparse
import math
import os.path as osp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data

from model import *

from util import dataset
from util import transform_new as transform, config
from util.util import (
    AverageMeter,
    intersectionAndUnionGPU,
    get_model_para_number,
    setup_seed,
    get_logger,
    get_save_path,
    check_makedirs,
)

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)
val_manual_seed = 123
setup_seed(val_manual_seed, True)
seed_array = [321]
val_num = len(seed_array)


def visualize_results(input_tensor, target, output, save_dir, query_name=None, class_id=None):
    from PIL import Image

    os.makedirs(save_dir, exist_ok=True)

    def apply_mask(img, mask, color=(255, 0, 0), alpha=0.5):
        img = img.astype(np.float32) / 255.0
        mask = mask.astype(np.uint8)
        color = np.array(color) / 255.0

        overlay = img.copy()
        for c in range(3):
            overlay[:, :, c] = np.where(
                mask == 1,
                img[:, :, c] * (1 - alpha) + alpha * color[c],
                img[:, :, c]
            )
        return (overlay * 255).astype(np.uint8)

    img = input_tensor[0, :3].detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img - img.min()) / (img.max() - img.min() + 1e-5)
    img = (img * 255).astype(np.uint8)

    H, W = img.shape[:2]

    gt = target.detach().cpu().numpy()

    if gt.ndim == 1 and gt.size == H * W:
        gt = gt.reshape(H, W)
    elif gt.ndim == 3 and gt.shape[0] == 1:
        gt = gt[0]
    elif gt.ndim == 3 and gt.shape[2] == 1:
        gt = gt[:, :, 0]
    elif gt.ndim != 2:
        raise ValueError(f"GT mask wrong shape: {gt.shape}")

    gt = (gt > 0).astype(np.uint8)

    pred = output.detach().cpu().squeeze().numpy()

    if pred.ndim == 1 and pred.size == H * W:
        pred = pred.reshape(H, W)
    elif pred.ndim != 2:
        raise ValueError(f"Pred mask wrong shape: {pred.shape}")

    pred = (pred > 0.5).astype(np.uint8)

    if gt.shape != (H, W):
        gt = np.array(Image.fromarray(gt).resize((W, H), Image.NEAREST))

    if pred.shape != (H, W):
        pred = np.array(Image.fromarray(pred).resize((W, H), Image.NEAREST))

    img_pil = Image.fromarray(img)
    gt_overlay = Image.fromarray(apply_mask(img, gt, color=(255, 0, 0)))
    pred_overlay = Image.fromarray(apply_mask(img, pred, color=(0, 255, 0)))

    all_imgs = [img_pil, gt_overlay, pred_overlay]

    widths, heights = zip(*(im.size for im in all_imgs))
    canvas = Image.new("RGB", (sum(widths), max(heights)))

    x = 0
    for im in all_imgs:
        canvas.paste(im, (x, 0))
        x += im.size[0]

    if query_name is not None:
        fname = os.path.splitext(os.path.basename(str(query_name)))[0]
    elif class_id is not None:
        fname = f"class_{class_id}"
    else:
        fname = "sample"

    save_path = os.path.join(save_dir, f"{fname}.png")
    canvas.save(save_path)

    return save_path


def visualize_results_all(
        query_img_tensor,
        query_gt_tensor,
        pred_tensor,
        support_img_tensor,
        support_mask_tensor,
        save_dir,
        query_name=None,
        class_id=None):
    from PIL import Image

    os.makedirs(save_dir, exist_ok=True)

    def to_numpy_img(t):
        if t.dim() == 4:
            t = t[0]
        t = t[:3].detach().cpu().numpy()
        t = np.transpose(t, (1, 2, 0))
        t = (t - t.min()) / (t.max() - t.min() + 1e-5)
        return (t * 255).astype(np.uint8)

    def to_numpy_mask(t, H, W):
        m = t.detach().cpu().numpy()
        m = np.squeeze(m)

        if m.ndim == 1 and m.size == H * W:
            m = m.reshape(H, W)

        if m.ndim == 3 and m.shape[0] == 1:
            m = m[0]

        if m.ndim == 3 and m.shape[2] == 1:
            m = m[:, :, 0]

        if m.ndim != 2:
            raise ValueError(f"Mask shape invalid: {m.shape}")

        m = (m > 0).astype(np.uint8) * 255

        if m.shape != (H, W):
            m = np.array(Image.fromarray(m).resize((W, H), Image.NEAREST))

        return (m > 127).astype(np.uint8)

    def overlay(img, mask, color, alpha=0.5):
        img = img.astype(np.float32) / 255.0
        color = np.array(color) / 255.0
        out = img.copy()
        for c in range(3):
            out[:, :, c] = np.where(
                mask == 1,
                img[:, :, c] * (1 - alpha) + alpha * color[c],
                img[:, :, c]
            )
        return (out * 255).astype(np.uint8)

    support_imgs = []
    support_overlays = []

    if support_img_tensor.dim() == 5:
        support_img_tensor = support_img_tensor[0]

    if support_mask_tensor.dim() == 4:
        support_mask_tensor = support_mask_tensor[0]

    if support_img_tensor.dim() == 3:
        support_img_tensor = support_img_tensor.unsqueeze(0)

    if support_mask_tensor.dim() == 2:
        support_mask_tensor = support_mask_tensor.unsqueeze(0)

    shot = support_img_tensor.size(0)

    for i in range(shot):
        s_img = to_numpy_img(support_img_tensor[i])
        Hs, Ws = s_img.shape[:2]
        s_mask = to_numpy_mask(support_mask_tensor[i], Hs, Ws)

        s_overlay = overlay(s_img, s_mask, (0, 0, 255))

        support_imgs.append(Image.fromarray(s_img))
        support_overlays.append(Image.fromarray(s_overlay))

    q_img = to_numpy_img(query_img_tensor)
    H, W = q_img.shape[:2]

    q_gt = to_numpy_mask(query_gt_tensor, H, W)
    q_pred = to_numpy_mask(pred_tensor, H, W)

    q_gt_overlay = Image.fromarray(overlay(q_img, q_gt, (255, 0, 0)))
    q_pred_overlay = Image.fromarray(overlay(q_img, q_pred, (0, 255, 0)))
    q_img = Image.fromarray(q_img)

    images = []
    for i in range(shot):
        images.append(support_imgs[i])
        images.append(support_overlays[i])

    images += [q_img, q_gt_overlay, q_pred_overlay]

    widths, heights = zip(*(im.size for im in images))
    canvas = Image.new("RGB", (sum(widths), max(heights)))

    x = 0
    for im in images:
        canvas.paste(im, (x, 0))
        x += im.size[0]

    if query_name is not None:
        fname = os.path.splitext(os.path.basename(str(query_name)))[0]
    elif class_id is not None:
        fname = f"class_{class_id}"
    else:
        fname = "sample"

    save_path = os.path.join(save_dir, f"{fname}.png")
    canvas.save(save_path)

    return save_path


def get_parser():
    parser = argparse.ArgumentParser(description='PyTorch Few-Shot Semantic Segmentation')
    parser.add_argument('--arch', type=str, default='FSSAM')
    parser.add_argument('--viz', action='store_true', default=False, help='visualize results')
    parser.add_argument('--config', type=str, default='config/coco/coco_split3_resnet50.yaml',
                        help='config file')
    parser.add_argument('--num_refine', type=int, default=3,
                        help='number of memory refinement')
    parser.add_argument('--ver_refine', type=str, default="v1",
                        help='version of memory refinement')
    parser.add_argument('--k1', type=float, default=0.3,
                        help='number of memory refinement')
    parser.add_argument('--k2', type=float, default=0.2,
                        help='number of memory refinement')
    parser.add_argument('--ver_dino', type=str, default="dinov2_vitb14",
                        choices=["dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"],
                        help='version of dino')
    parser.add_argument('--shot_fusion', type=str, default="mean",
                        choices=["mean"],
                        help='multi-shot prior fusion mode')
    parser.add_argument('--episode', help='number of test episodes', type=int, default=1000)
    parser.add_argument('--opts', help='see config/ade20k/ade20k_pspnet50.yaml for all options', default=None,
                        nargs=argparse.REMAINDER)
    args = parser.parse_args()

    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg = config.merge_cfg_from_args(cfg, args)
    if args.opts is not None:
        cfg = config.merge_cfg_from_list(cfg, args.opts)
    return cfg


def get_model(args):
    model = eval(args.arch).OneModel(args)
    optimizer = model.get_optim(model, args, LR=args.base_lr)

    model = model.cuda()

    get_save_path(args)
    check_makedirs(args.snapshot_path)
    check_makedirs(args.result_path)

    if args.weight:
        weight_path = osp.join(args.snapshot_path, args.weight)
        if os.path.isfile(weight_path):
            logger.info("=> loading checkpoint '{}'".format(weight_path))
            checkpoint = torch.load(weight_path, map_location=torch.device('cpu'))
            args.start_epoch = checkpoint['epoch']
            new_param = checkpoint['state_dict']
            try:
                model.load_state_dict(new_param)
            except RuntimeError:
                for key in list(new_param.keys()):
                    new_param[key[7:]] = new_param.pop(key)
                model.load_state_dict(new_param)
            optimizer.load_state_dict(checkpoint['optimizer'])
            logger.info("=> loaded checkpoint '{}' (epoch {})".format(weight_path, checkpoint['epoch']))
        else:
            logger.info("=> no checkpoint found at '{}'".format(weight_path))

    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    total_number, learnable_number = get_model_para_number(model)
    print('Number of Parameters: %d' % (total_number))
    print('Number of Learnable Parameters: %d' % (learnable_number))
    return model, optimizer


def main():
    global args, logger, writer
    args = get_parser()
    logger = get_logger()
    args.distributed = True if torch.cuda.device_count() > 1 else False
    print(args)

    if args.manual_seed is not None:
        setup_seed(args.manual_seed, args.seed_deterministic)

    logger.info("=> creating model ...")
    model, optimizer = get_model(args)
    logger.info(model)

    value_scale = 255
    mean = [0.485, 0.456, 0.406]
    mean = [item * value_scale for item in mean]
    std = [0.229, 0.224, 0.225]
    std = [item * value_scale for item in std]
    if args.evaluate:
        if args.resized_val:
            val_transform = transform.Compose([
                transform.Resize(size=args.val_size),
                transform.ToTensor()
            ])
        else:
            val_transform = transform.Compose([
                transform.test_Resize(size=args.val_size),
                transform.ToTensor()
            ])
        if args.data_set in ['pascal', 'coco', 'isaid', 'dlrsdmining']:
            val_data = dataset.SemData(split=args.split, shot=args.shot, data_root=args.data_root,
                                       data_list=args.val_list, transform=val_transform,
                                       mode='test', ann_type=args.ann_type,
                                       data_set=args.data_set,
                                       use_split_coco=args.use_split_coco)
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size_val, shuffle=True,
                                                 num_workers=args.workers, pin_memory=False, sampler=None)

    model_to_set = model.module if hasattr(model, "module") else model
    if hasattr(model_to_set, "shot_fusion"):
        model_to_set.shot_fusion = "mean"

    all_results = {}
    import json
    weight_path = osp.join(args.snapshot_path, args.weight)
    save_dir = osp.dirname(weight_path)

    print('\nShot fusion: mean')
    validate(val_loader, model, 321, args.episode, warmup=True)

    start_time = time.time()
    FBIoU_array = np.zeros(val_num)
    mIoU_array = np.zeros(val_num)
    pIoU_array = np.zeros(val_num)
    for val_id in range(val_num):
        val_seed = seed_array[val_id]
        print('Val: [{}/{}] \t Seed: {}'.format(val_id + 1, val_num, val_seed))
        fb_iou, miou, piou, class_iou = validate(val_loader, model, val_seed, args.episode)
        FBIoU_array[val_id], mIoU_array[val_id], pIoU_array[val_id] = fb_iou, miou, piou
        class_iou_all = class_iou

    total_time = time.time() - start_time
    t_m, t_s = divmod(total_time, 60)
    t_h, t_m = divmod(t_m, 60)
    total_time = '{:02d}h {:02d}m {:02d}s'.format(int(t_h), int(t_m), int(t_s))

    print('\nTotal running time: {}'.format(total_time))
    print('Seed0: {}'.format(val_manual_seed))
    print('Seed:  {}'.format(seed_array))
    print('mIoU:  {}'.format(np.round(mIoU_array, 4)))
    print('FBIoU: {}'.format(np.round(FBIoU_array, 4)))
    print('pIoU:  {}'.format(np.round(pIoU_array, 4)))
    print('-' * 43)
    print('Best_Seed_m: {} \t Best_Seed_F: {} \t Best_Seed_p: {}'.format(seed_array[mIoU_array.argmax()],
                                                                         seed_array[FBIoU_array.argmax()],
                                                                         seed_array[pIoU_array.argmax()]))
    print('Best_mIoU: {:.4f} \t Best_FBIoU: {:.4f} \t Best_pIoU: {:.4f}'.format(
        mIoU_array.max(), FBIoU_array.max(), pIoU_array.max()))
    print('Mean_mIoU: {:.4f} \t Mean_FBIoU: {:.4f} \t Mean_pIoU: {:.4f}'.format(
        mIoU_array.mean(), FBIoU_array.mean(), pIoU_array.mean()))

    result_dict = {
        "weight": args.weight,
        "shot": args.shot,
        "shot_fusion": "mean",
        "dataset": args.data_set,
        "episode": args.episode,
        "seed": seed_array,
        "mIoU_array": mIoU_array.tolist(),
        "FBIoU_array": FBIoU_array.tolist(),
        "pIoU_array": pIoU_array.tolist(),
        "mean_mIoU": float(mIoU_array.mean()),
        "mean_FBIoU": float(FBIoU_array.mean()),
        "mean_pIoU": float(pIoU_array.mean()),
        "best_mIoU": float(mIoU_array.max()),
        "per_class_mIoU": [float(x) for x in class_iou_all],
        "best_FBIoU": float(FBIoU_array.max()),
        "best_pIoU": float(pIoU_array.max()),
        "time": total_time
    }
    all_results["mean"] = result_dict

    json_name = osp.splitext(osp.basename(weight_path))[0] + f"_shot{args.shot}_result.json"
    json_path = osp.join(save_dir, json_name)
    with open(json_path, "w") as f:
        json.dump(result_dict, f, indent=4)

    print(f"\nResult saved to: {json_path}")
    print('\nShot fusion result:')
    print('mean: mIoU {:.4f}, FBIoU {:.4f}, pIoU {:.4f}'.format(
        result_dict["mean_mIoU"], result_dict["mean_FBIoU"], result_dict["mean_pIoU"]))


def validate(val_loader, model, val_seed, episode, warmup=False):
    if not warmup:
        logger.info('>>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>')
    batch_time = AverageMeter()
    model_time = AverageMeter()
    data_time = AverageMeter()
    loss_meter = AverageMeter()

    intersection_meter = AverageMeter()
    union_meter = AverageMeter()
    target_meter = AverageMeter()
    is_main_process = True
    full_count = len(val_loader.dataset) 
    print(f"Total samples in val dataset: {full_count}")
    if args.data_set == 'pascal':
        test_num = 1000
        split_gap = 5
    elif args.data_set == 'coco':
        test_num = episode if not warmup else 1000
        split_gap = 20
    elif args.data_set == 'isaid':
        test_num = full_count
        split_gap = 5
    elif args.data_set == 'dlrsdmining':
        test_num = full_count
        split_gap = 6

    class_intersection_meter = [0] * split_gap
    class_union_meter = [0] * split_gap

    setup_seed(val_seed, args.seed_deterministic)

    pos_weight = torch.ones([1]).cuda() * 2
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.eval()
    end = time.time()
    val_start = end

    assert test_num % args.batch_size_val == 0
    db_epoch = math.ceil(test_num / (len(val_loader) - args.batch_size_val))
    iter_num = 0

    class_counts = {}

    for e in range(db_epoch):
        for i, (input, target, s_input, s_mask, subcls, ori_label, query_id) in enumerate(val_loader):
            if iter_num == 1 and warmup: break

            if iter_num * args.batch_size_val >= test_num:
                break
            iter_num += 1
            data_time.update(time.time() - end)

            s_input = s_input.cuda(non_blocking=True)
            s_mask = s_mask.cuda(non_blocking=True)
            input = input.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            ori_label = ori_label.cuda(non_blocking=True)
            query_id = query_id[0] if isinstance(query_id, list) else query_id
            priors = None

            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                    start_time = time.time()
                    output, priors = model(
                        s_x=s_input,
                        s_y=s_mask,
                        x=input,
                        y_m=target,
                        cat_idx=subcls,
                        priors=priors,
                        query_id=query_id,
                    )

                    model_time.update(time.time() - start_time)

                    if args.ori_resize:
                        output = F.interpolate(output.unsqueeze(0), size=ori_label.size()[-2:], mode='bilinear', align_corners=True)
                        output = output.squeeze(0)
                        target = ori_label.long()

                    output = F.interpolate(output.unsqueeze(0), size=target.size()[1:], mode='bilinear', align_corners=True)
                    output = output.squeeze(0)
                    label = target.clone()
                    label[label == 255] = 0
                    loss = criterion(output, label.float())

            output = torch.sigmoid(output)
            output[output >= 0.5] = 1
            output[output < 0.5] = 0
            subcls = subcls[0].cpu().numpy()[0]

            try:
                c_idx = int(subcls.item()) if hasattr(subcls, 'item') else int(subcls[0])
            except Exception:
                c_idx = int(subcls)

            if c_idx not in class_counts:
                class_counts[c_idx] = 0

            if args.viz and class_counts[c_idx] < 500:
                if class_counts[c_idx] == 1:
                    print(f"Visualizing class {c_idx}, query_id: {query_id}, subcls: {subcls}, iter_num: {iter_num}")
                    print(f"path: {osp.join(args.result_path, 'vis', f'class_{c_idx}', f'{query_id}.png')}")
                class_dir = osp.join(args.result_path, 'vis', f'class_{c_idx}')

                visualize_results_all(
                    query_img_tensor=input,
                    query_gt_tensor=target,
                    pred_tensor=output,
                    support_img_tensor=s_input,
                    support_mask_tensor=s_mask,
                    save_dir=class_dir,
                    query_name=f"{query_id}",
                    class_id=c_idx
                )
                class_counts[c_idx] += 1

            intersection, union, new_target = intersectionAndUnionGPU(output, target, args.classes, args.ignore_label)
            intersection, union, new_target = intersection.cpu().numpy(), union.cpu().numpy(), new_target.cpu().numpy()
            intersection_meter.update(intersection), union_meter.update(union), target_meter.update(new_target)
            class_intersection_meter[subcls] += intersection[1]
            class_union_meter[subcls] += union[1]

            accuracy = sum(intersection_meter.val) / (sum(target_meter.val) + 1e-10)
            loss_meter.update(loss.item(), input.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

            remain_iter = test_num / args.batch_size_val - iter_num
            remain_time = remain_iter * batch_time.avg
            t_m, t_s = divmod(remain_time, 60)
            t_h, t_m = divmod(t_m, 60)
            remain_time = '{:02d}:{:02d}:{:02d}'.format(int(t_h), int(t_m), int(t_s))

            if ((i + 1) % round((test_num / 25)) == 0):
                logger.info('Test: [{}/{}] '
                            'Data {data_time.val:.3f} ({data_time.avg:.3f}) '
                            'Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) '
                            'Remain {remain_time} '
                            'Loss {loss_meter.val:.4f} ({loss_meter.avg:.4f}) '
                            'Accuracy {accuracy:.4f}.'.format(iter_num * args.batch_size_val, test_num,
                                                              data_time=data_time,
                                                              batch_time=batch_time,
                                                              remain_time=remain_time,
                                                              loss_meter=loss_meter,
                                                              accuracy=accuracy))
    if not warmup:
        val_time = time.time() - val_start

        iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
        mIoU = np.mean(iou_class)

        class_iou_class = []
        class_miou = 0
        for i in range(len(class_intersection_meter)):
            class_iou = class_intersection_meter[i] / (class_union_meter[i] + 1e-10)
            class_iou_class.append(class_iou)
            class_miou += class_iou

        class_miou = class_miou * 1.0 / len(class_intersection_meter)
        logger.info('meanIoU---Val result: mIoU {:.4f}.'.format(class_miou))
        logger.info('<<<<<<< Novel Results <<<<<<<')
        for i in range(split_gap):
            logger.info('Class_{} Result: iou {:.4f}.'.format(i + 1, class_iou_class[i]))

        logger.info('FBIoU---Val result: FBIoU {:.4f}.'.format(mIoU))
        for i in range(args.classes):
            logger.info('Class_{} Result: iou_f {:.4f}.'.format(i, iou_class[i]))
        logger.info('<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<')

        print('total time: {:.4f}, avg inference time: {:.4f}, count: {}'.format(
            val_time, model_time.avg, test_num))

        return mIoU, class_miou, iou_class[1], class_iou_class


if __name__ == '__main__':
    main()
