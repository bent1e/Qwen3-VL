import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Union
from transformers import Trainer
from transformers.modeling_utils import PreTrainedModel
from transformers.trainer_utils import PredictionOutput
from qwenvl.data.data_processor import IGNORE_INDEX
import math


class CustomQwenVLTrainer(Trainer):
    """
    自定义Trainer类，用于在训练过程中提取vision token，
    计算第15层的注意力，并与bbox计算分数作为新增的loss。
    """
    
    def __init__(self, *args, **kwargs):
        # 提取额外参数
        self.attention_loss_weight = kwargs.pop('attention_loss_weight', 0.1)
        self.attention_layer_idx = kwargs.pop('attention_layer_idx', 14)  # 第15层（索引从0开始）
        self.vision_start_token_id = kwargs.pop('vision_start_token_id', 151655)  # 对应'<|vision_start|>'
        self.vision_end_token_id = kwargs.pop('vision_end_token_id', 151656)      # 对应'<|vision_end|>'
        
        super().__init__(*args, **kwargs)
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """
        重写compute_loss方法以添加基于注意力的bbox损失
        """
        # 获取原始模型输出
        outputs = model(**inputs, output_attentions=True)
        lm_loss = outputs.loss
        
        # 计算注意力损失
        attention_loss = self._compute_attention_bbox_loss(model, inputs, outputs)
        
        # 总损失 = 原始语言模型损失 + 注意力损失
        total_loss = lm_loss + self.attention_loss_weight * attention_loss
        
        if return_outputs:
            outputs.loss = total_loss
            return total_loss, outputs
        else:
            return total_loss
    
    def _compute_attention_bbox_loss(self, model, inputs, outputs):
        """
        计算注意力与bbox之间的损失
        """
        # 检查输入中是否包含bbox信息
        if 'bbox_coords' not in inputs:
            # 如果没有bbox信息，返回0损失
            return torch.tensor(0.0, device=self.args.device, requires_grad=True)
        
        # 获取注意力权重 (来自第15层)
        # outputs.attentions 是一个元组，每个元素对应一层的注意力权重
        if len(outputs.attentions) <= self.attention_layer_idx:
            # 如果模型层数不够，使用最后一层
            attention_layer_idx = len(outputs.attentions) - 1
        else:
            attention_layer_idx = self.attention_layer_idx
            
        # 获取指定层的注意力权重
        # 形状: (batch_size, num_heads, seq_len, seq_len)
        attention_weights = outputs.attentions[attention_layer_idx]
        
        batch_size = attention_weights.size(0)
        total_attention_loss = torch.tensor(0.0, device=attention_weights.device, requires_grad=True)
        
        # 遍历批次中的每个样本
        for i in range(batch_size):
            # 获取当前样本的输入ID序列
            input_ids = inputs['input_ids'][i]  # (seq_len,)
            
            # 找到视觉token的起始和结束位置
            vision_start_pos = (input_ids == self.vision_start_token_id).nonzero(as_tuple=True)[0]
            vision_end_pos = (input_ids == self.vision_end_token_id).nonzero(as_tuple=True)[0]
            
            if len(vision_start_pos) == 0 or len(vision_end_pos) == 0:
                continue  # 跳过没有视觉token的样本
                
            vision_start = vision_start_pos[0] + 1  # 不包括开始标记
            vision_end = vision_end_pos[0]  # 不包括结束标记
            
            # 获取视觉token区域的注意力权重
            # 使用最后一个文本token对视觉token的注意力（因果注意力）
            last_text_token_idx = (input_ids != self.vision_start_token_id).sum().item() - 1
            # 确保我们关注的是生成阶段的token
            last_text_token_idx = min(last_text_token_idx, len(input_ids) - 1)
            
            # 获取最后几个非填充token的索引
            attention_scores = attention_weights[i, :, last_text_token_idx, vision_start:vision_end]  # (num_heads, vision_tokens)
            
            # 平均所有头的注意力
            mean_attention = attention_scores.mean(dim=0)  # (vision_tokens,)
            
            # 获取图像网格形状
            if 'image_grid_thw' in inputs:
                # 获取当前样本的图像网格信息
                grid_info = inputs['image_grid_thw'][i] if inputs['image_grid_thw'].dim() > 1 else inputs['image_grid_thw']
                
                # 计算网格的高度和宽度
                if grid_info.numel() >= 3:
                    grid_h, grid_w = grid_info[1:].tolist()  # 取H和W维度
                else:
                    # 默认网格大小，可以根据实际情况调整
                    grid_h = grid_w = int(math.sqrt(mean_attention.size(0)))
            else:
                # 默认假设为正方形网格
                grid_size = int(math.sqrt(mean_attention.size(0)))
                grid_h = grid_w = grid_size
            
            # 将注意力分数重塑为2D网格
            try:
                attention_map = mean_attention.view(grid_h, grid_w)  # (H, W)
            except RuntimeError:
                # 如果无法重塑，则跳过此样本
                continue
            
            # 获取当前样本的bbox坐标
            if inputs['bbox_coords'].dim() == 3:
                bbox_coords = inputs['bbox_coords'][i]  # (num_bboxes, 4) - [x1, y1, x2, y2]
            else:
                bbox_coords = inputs['bbox_coords']
            
            # 过滤掉填充的bbox (-100表示填充)
            valid_bboxes = bbox_coords[bbox_coords[:, 0] != -100]
            
            if valid_bboxes.size(0) == 0:
                continue  # 如果没有有效bbox，跳过
            
            # 计算每个bbox区域内的平均注意力分数
            bbox_attention_scores = []
            
            for bbox in valid_bboxes:
                x1, y1, x2, y2 = bbox.tolist()
                
                # 将归一化的bbox坐标转换为网格坐标
                x1_grid = max(0, min(grid_w - 1, int(x1 * grid_w)))
                y1_grid = max(0, min(grid_h - 1, int(y1 * grid_h)))
                x2_grid = max(0, min(grid_w - 1, int(x2 * grid_w)))
                y2_grid = max(0, min(grid_h - 1, int(y2 * grid_h)))
                
                # 确保边界有效
                if x2_grid <= x1_grid or y2_grid <= y1_grid:
                    continue
                
                # 在bbox区域内计算平均注意力
                bbox_region = attention_map[y1_grid:y2_grid+1, x1_grid:x2_grid+1]
                avg_attention = bbox_region.mean()
                bbox_attention_scores.append(avg_attention)
            
            if len(bbox_attention_scores) == 0:
                continue
            
            # 计算理想情况下的注意力分布（在bbox区域应该有高注意力）
            # 创建一个理想注意力图，其中bbox区域有高值
            ideal_attention = torch.zeros_like(attention_map)
            for bbox in valid_bboxes:
                x1, y1, x2, y2 = bbox.tolist()
                x1_grid = max(0, min(grid_w - 1, int(x1 * grid_w)))
                y1_grid = max(0, min(grid_h - 1, int(y1 * grid_h)))
                x2_grid = max(0, min(grid_w - 1, int(x2 * grid_w)))
                y2_grid = max(0, min(grid_h - 1, int(y2 * grid_h)))
                
                if x2_grid > x1_grid and y2_grid > y1_grid:
                    ideal_attention[y1_grid:y2_grid+1, x1_grid:x2_grid+1] = 1.0
            
            # 计算当前注意力图与理想注意力图之间的差异
            attention_diff = F.mse_loss(attention_map, ideal_attention)
            total_attention_loss = total_attention_loss + attention_diff
        
        # 计算批次平均损失
        if batch_size > 0:
            total_attention_loss = total_attention_loss / batch_size
        else:
            total_attention_loss = torch.tensor(0.0, device=attention_weights.device, requires_grad=True)
        
        return total_attention_loss


def compute_visual_attention_loss(model, inputs, attention_layer_idx=14, 
                                 vision_start_token_id=151655, vision_end_token_id=151656):
    """
    独立函数，用于计算视觉注意力损失
    """
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    # 检查输入中是否包含bbox信息
    if 'bbox_coords' not in inputs:
        return torch.tensor(0.0, device=inputs['input_ids'].device)
    
    # 获取指定层的注意力权重
    if len(outputs.attentions) <= attention_layer_idx:
        attention_layer_idx = len(outputs.attentions) - 1
    
    attention_weights = outputs.attentions[attention_layer_idx]
    
    batch_size = attention_weights.size(0)
    total_attention_loss = 0.0
    
    for i in range(batch_size):
        input_ids = inputs['input_ids'][i]
        
        # 找到视觉token的位置
        vision_start_pos = (input_ids == vision_start_token_id).nonzero(as_tuple=True)[0]
        vision_end_pos = (input_ids == vision_end_token_id).nonzero(as_tuple=True)[0]
        
        if len(vision_start_pos) == 0 or len(vision_end_pos) == 0:
            continue
            
        vision_start = vision_start_pos[0] + 1
        vision_end = vision_end_pos[0]
        
        # 获取生成阶段的注意力（最后一个非填充token对视觉token的注意力）
        non_pad_mask = (input_ids != model.config.pad_token_id)
        last_gen_token_idx = torch.where(non_pad_mask)[0][-1].item()  # 最后一个非填充token
        
        attention_scores = attention_weights[i, :, last_gen_token_idx, vision_start:vision_end]
        mean_attention = attention_scores.mean(dim=0)  # 平均所有注意力头
        
        # 获取网格尺寸
        if 'image_grid_thw' in inputs:
            grid_info = inputs['image_grid_thw'][i] if inputs['image_grid_thw'].dim() > 1 else inputs['image_grid_thw']
            if grid_info.numel() >= 3:
                grid_h, grid_w = grid_info[1:].tolist()
            else:
                grid_size = int(math.sqrt(mean_attention.size(0)))
                grid_h = grid_w = grid_size
        else:
            grid_size = int(math.sqrt(mean_attention.size(0)))
            grid_h = grid_w = grid_size
        
        # 重塑注意力图为2D网格
        try:
            attention_map = mean_attention.view(grid_h, grid_w)
        except RuntimeError:
            continue
        
        # 获取bbox坐标
        if inputs['bbox_coords'].dim() == 3:
            bbox_coords = inputs['bbox_coords'][i]
        else:
            bbox_coords = inputs['bbox_coords']
        
        # 过滤有效bbox
        valid_bboxes = bbox_coords[bbox_coords[:, 0] != -100]
        
        if valid_bboxes.size(0) == 0:
            continue
        
        # 创建理想注意力图
        ideal_attention = torch.zeros_like(attention_map)
        for bbox in valid_bboxes:
            x1, y1, x2, y2 = bbox.tolist()
            x1_grid = max(0, min(grid_w - 1, int(x1 * grid_w)))
            y1_grid = max(0, min(grid_h - 1, int(y1 * grid_h)))
            x2_grid = max(0, min(grid_w - 1, int(x2 * grid_w)))
            y2_grid = max(0, min(grid_h - 1, int(y2 * grid_h)))
            
            if x2_grid > x1_grid and y2_grid > y1_grid:
                ideal_attention[y1_grid:y2_grid+1, x1_grid:x2_grid+1] = 1.0
        
        # 计算MSE损失
        attention_loss = F.mse_loss(attention_map, ideal_attention)
        total_attention_loss += attention_loss.item()
    
    avg_attention_loss = total_attention_loss / batch_size if batch_size > 0 else 0.0
    return torch.tensor(avg_attention_loss, device=inputs['input_ids'].device, requires_grad=True)