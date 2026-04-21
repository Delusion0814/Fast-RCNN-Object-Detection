import math

import torch
import torch.nn as nn
import torchvision
from torchvision import models
from torchvision.ops import roi_pool, nms
import torch.nn.functional as F

from utils import compute_offsets, assign_label, generate_proposal
from loss import ClsScoreRegression, BboxRegression


class FeatureExtractor(nn.Module):
    """
    Image feature extraction with MobileNet.
    """
    def __init__(self, reshape_size=224, pooling=False, verbose=False):
        super().__init__()

        self.mobilenet = models.mobilenet_v2(pretrained=True)
        self.mobilenet = nn.Sequential(*list(self.mobilenet.children())[:-1]) # Remove the last classifier

        # average pooling
        if pooling:
            self.mobilenet.add_module('LastAvgPool', nn.AvgPool2d(math.ceil(reshape_size/32.))) # input: N x 1280 x 7 x 7

        for i in self.mobilenet.named_parameters():
            i[1].requires_grad = True # fine-tune all

    def forward(self, img, verbose=False):
        """
        Inputs:
        - img: Batch of resized images, of shape Nx3x224x224

        Outputs:
        - feat: Image feature, of shape Nx1280 (pooled) or Nx1280x7x7
        """
        num_img = img.shape[0]

        img_prepro = img

        feat = []
        process_batch = 500
        for b in range(math.ceil(num_img/process_batch)):
            feat.append(self.mobilenet(img_prepro[b*process_batch:(b+1)*process_batch]
                                    ).squeeze(-1).squeeze(-1)) # forward and squeeze
        feat = torch.cat(feat)

        if verbose:
            print('Output feature shape: ', feat.shape)

        return feat


class FastRCNN(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=256, num_classes=20, \
                roi_output_w=2, roi_output_h=2, drop_ratio=0.3):
        super().__init__()

        assert(num_classes != 0)
        self.num_classes = num_classes
        self.roi_output_w, self.roi_output_h = roi_output_w, roi_output_h
        self.feat_extractor = FeatureExtractor()
        ##############################################################################
        # TODO: Declare the cls & bbox heads (in Fast R-CNN).                        #
        # The cls & bbox heads share a sequential module with a Linear layer,        #
        # followed by a Dropout (p=drop_ratio), a ReLU nonlinearity and another      #
        # Linear layer.                                                              #
        # The cls head is a Linear layer that predicts num_classes + 1 (background). #
        # The bbox head is a Linear layer that predicts offsets(dim=4).              #
        # HINT: The dimension of the two Linear layers are in_dim -> hidden_dim and  #
        # hidden_dim -> hidden_dim.                                                  #
        ##############################################################################
        # Replace "pass" statement with your code

        # 2层共享全连接网络
        self.shared_fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),  
            nn.Dropout(p=drop_ratio),       
            nn.ReLU(),                      
            nn.Linear(hidden_dim, hidden_dim)
        )
        # 分类头
        self.cls_head = nn.Linear(hidden_dim, num_classes + 1)
        # 预测头
        self.bbox_head = nn.Linear(hidden_dim, 4)

        ##############################################################################
        #                               END OF YOUR CODE                             #
        ##############################################################################

    def forward(self, images, bboxes, bbox_batch_ids, proposals, proposal_batch_ids):
        """
        Training-time forward pass for our two-stage Faster R-CNN detector.

        Inputs:
        - images: Tensor of shape (B, 3, H, W) giving input images
        - bboxes: Tensor of shape (N, 5) giving ground-truth bounding boxes
        and category labels, from the dataloader, where N is the total number
        of GT boxes in the batch
        - bbox_batch_ids: Tensor of shape (N, ) giving the index (in the batch)
        of the image that each GT box belongs to
        - proposals: Tensor of shape (M, 4) giving the proposals for input images, 
        where M is the total number of proposals in the batch
        - proposal_batch_ids: Tensor of shape (M, ) giving the index of the image 
        that each proposals belongs to

        Outputs:
        - total_loss: Torch scalar giving the overall training loss.
        """
        w_cls = 1 # for cls_scores
        w_bbox = 1 # for offsets
        total_loss = None
        ##############################################################################
        # TODO: Implement the forward pass of Fast R-CNN.                            #
        # A few key steps are outlined as follows:                                   #
        # i) Extract image feature.                                                  #
        # ii) Perform RoI Pool on proposals and meanpool the feature in the spatial  #
        #     dimension.                                                             #
        # iii) Pass the RoI feature through the shared-fc layer. Predict             #
        #      classification scores and box offsets                                 #
        # iv) Assign the proposals with targets of each image.                       #
        #     HINT: Use `assign_label` in utils.py.                                  #
        #     NOTE: foreground ids are in [0, self.num_classes-1], and background id #
        #           is self.num_classes. (see dataset.py)                            #
        # v) Compute the cls_loss between the predicted class_prob and GT_class      #
        #    (For poistive & negative proposals)                                     #
        #    Compute the bbox_loss between the offsets and GT_offsets                #
        #    (For positive proposals)                                                #
        #    Compute the total_loss which is formulated as:                          #
        #    total_loss = w_cls*cls_loss + w_bbox*bbox_loss.                         #
        ##############################################################################
        # Replace "pass" statement with your code
        B, _, H, W = images.shape

        device = images.device
        bboxes = bboxes.to(device)
        bbox_batch_ids = bbox_batch_ids.to(device)
        proposals = proposals.to(device)
        proposal_batch_ids = proposal_batch_ids.to(device)

        # extract image feature
        features = self.feat_extractor(images)
        assert features.shape == (B, 1280, 7, 7), "特征图形状错误"

        # perform RoI Pool & mean pool
        rois = torch.cat([
            proposal_batch_ids.unsqueeze(1).float(),  
            proposals
        ], dim=1)  

        roi_pooled = roi_pool(
            features,
            rois,
            output_size=(self.roi_output_h, self.roi_output_w)  
        ) 

        roi_feats = torch.mean(roi_pooled, dim=[2, 3])

        # forward heads, get predicted cls scores & offsets               
        shared_feats = self.shared_fc(roi_feats)  
        cls_scores = self.cls_head(shared_feats)        
        offsets = self.bbox_head(shared_feats)

        # assign targets with proposals
        pos_masks, neg_masks, GT_labels, GT_offsets = [], [], [], []
        for img_idx in range(B):
            # get the positive/negative proposals and corresponding
            # GT box & class label of this image
            prop_mask = (proposal_batch_ids == img_idx)  
            img_proposals = proposals[prop_mask]  
            M_i = img_proposals.shape[0]
            gt_mask = (bbox_batch_ids == img_idx)  
            img_gt = bboxes[gt_mask]  

            if img_gt.shape[0] == 0:
                pos = torch.zeros(M_i, dtype=torch.bool, device=device)
                neg = torch.ones(M_i, dtype=torch.bool, device=device)
                gt_cls = torch.full((M_i,), self.num_classes, dtype=torch.long, device=device)
                bboxes_pos = torch.tensor([], dtype=torch.float32, device=device)
            else:
                pos, neg, gt_cls, bboxes_pos = assign_label(
                    proposals=img_proposals, 
                    bboxes=img_gt, 
                    background_id=self.num_classes
                )
            
            gt_box = torch.zeros((M_i, 4), device=device)
            if bboxes_pos.shape[0] > 0:
                pos_ind = torch.where(pos)[0]  
                gt_box[pos_ind] = bboxes_pos

            # 计算真实偏移量
            gt_offset = compute_offsets(
                anchors=img_proposals,  
                bboxes=gt_box        
            )

            # 收集当前图像的标签
            pos_masks.append(pos)
            neg_masks.append(neg)
            GT_labels.append(gt_cls)
            GT_offsets.append(gt_offset)

        # 拼接所有图像的标签
        pos_masks = torch.cat(pos_masks, dim=0)  
        neg_masks = torch.cat(neg_masks, dim=0)  
        GT_labels = torch.cat(GT_labels, dim=0) 
        GT_offsets = torch.cat(GT_offsets, dim=0)  

        # compute loss
        # 分类损失（使用正负样本）
        active_mask = pos_masks | neg_masks
        if active_mask.sum() > 0:
            cls_loss = ClsScoreRegression(
                cls_scores[active_mask],  
                GT_labels[active_mask],
                batch_size=B                
        )
        else:
            cls_loss = torch.tensor(0.0, device=cls_scores.device)
        
        # 回归损失（仅使用正样本）
        if pos_masks.sum() > 0:          
            bbox_loss = BboxRegression(
                offsets=offsets[pos_masks],       
                GT_offsets=GT_offsets[pos_masks],
                batch_size=B         
        )
        else:
            bbox_loss = torch.tensor(0.0, device=cls_scores.device)
        
        # 总损失
        total_loss = w_cls * cls_loss + w_bbox * bbox_loss
        ##############################################################################
        #                               END OF YOUR CODE                             #
        ##############################################################################
        return total_loss

    def inference(self, images, proposals, proposal_batch_ids, thresh=0.5, nms_thresh=0.7, debug_top_k=10):
        """"
        Inference-time forward pass for our two-stage Faster R-CNN detector
        
        Inputs:
        - images: Tensor of shape (B, 3, H, W) giving input images
        - proposals: Tensor of shape (M, 4) giving the proposals for input images, 
        where M is the total number of proposals in the batch
        - proposal_batch_ids: Tensor of shape (M, ) giving the index of the image 
        that each proposals belongs to
        - thresh: Threshold value on confidence probability. HINT: You can convert the
        classification score to probability using a softmax nonlinearity.
        - nms_thresh: IoU threshold for NMS
        
        We can output a variable number of predicted boxes per input image.
        In particular we assume that the input images[i] gives rise to P_i final
        predicted boxes.
        
        Outputs:
        - final_proposals: List of length (B,) where final_proposals[i] is a Tensor
        of shape (P_i, 4) giving the coordinates of the final predicted boxes for
        the input images[i]
        - final_conf_probs: List of length (B,) where final_conf_probs[i] is a
        Tensor of shape (P_i, 1) giving the predicted probabilites that the boxes
        in final_proposals[i] are objects (vs background)
        - final_class: List of length (B,), where final_class[i] is an int64 Tensor
        of shape (P_i, 1) giving the predicted category labels for each box in
        final_proposals[i].
        """
        final_proposals, final_conf_probs, final_class = None, None, None
        
        B = images.shape[0]
        M = proposals.shape[0]
        H_img, W_img = images.shape[2], images.shape[3]
        device = images.device

        # extract image feature
        features = self.feat_extractor(images)
        B_feat, C_feat, H_feat, W_feat = features.shape

        # perform RoI Pool & mean pool
        # 构造RoI Pooling输入格式
        rois = torch.cat([
            proposal_batch_ids.unsqueeze(1).float(),  
            proposals
        ], dim=1)  

        # 执行RoI Pooling
        roi_pooled = roi_pool(
            features,
            rois,
            output_size=(self.roi_output_h, self.roi_output_w)  
        )  

        # 空间维度平均池化
        roi_feats = torch.mean(roi_pooled, dim=[2, 3])  

        # forward heads, get predicted cls scores & offsets
        shared_feats = self.shared_fc(roi_feats)  
        cls_scores = self.cls_head(shared_feats)  
        offsets = self.bbox_head(shared_feats)

        # get predicted boxes & class label & confidence probability
        # 类别分数转换为概率
        cls_probs = F.softmax(cls_scores, dim=1)  

        # 确定候选框的最佳预测类别和置信度
        max_probs, pred_classes = cls_probs[:, :-1].max(dim=1)  

        # 生成最终预测框
        pred_boxes = generate_proposal(proposals.to(device), offsets)

        pred_boxes[:, 0] = torch.clamp(pred_boxes[:, 0], min=0, max=W_img)  # x1
        pred_boxes[:, 1] = torch.clamp(pred_boxes[:, 1], min=0, max=H_img)  # y1
        pred_boxes[:, 2] = torch.clamp(pred_boxes[:, 2], min=0, max=W_img)  # x2
        pred_boxes[:, 3] = torch.clamp(pred_boxes[:, 3], min=0, max=H_img)  # y2


        final_proposals = []
        final_conf_probs = []
        final_class = []
        # post-process to get final predictions
        for img_idx in range(B):
            # 筛选候选框
            img_mask = (proposal_batch_ids == img_idx)  
            img_boxes = pred_boxes[img_mask]          
            img_probs = max_probs[img_mask]           
            img_classes = pred_classes[img_mask]

            # filter by threshold
            thresh_mask = (img_probs > thresh)
            img_boxes = img_boxes[thresh_mask]
            img_probs = img_probs[thresh_mask]
            img_classes = img_classes[thresh_mask]

            # nms
            if img_boxes.numel() > 0:
                keep_indices = nms(img_boxes, img_probs, nms_thresh)
                keep_boxes = img_boxes[keep_indices]
                keep_probs = img_probs[keep_indices].unsqueeze(1)
                keep_classes = img_classes[keep_indices].unsqueeze(1).long()
            else:
                keep_boxes = torch.empty((0, 4), device=img_boxes.device)
                keep_probs = torch.empty((0, 1), device=img_probs.device)
                keep_classes = torch.empty((0, 1), dtype=torch.int64, device=img_classes.device)

            # 当前图像的最终结果
            final_proposals.append(keep_boxes)
            final_conf_probs.append(keep_probs)
            final_class.append(keep_classes)

        return final_proposals, final_conf_probs, final_class