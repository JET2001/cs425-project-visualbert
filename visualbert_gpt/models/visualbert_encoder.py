from .fusion import get_fusion_module , BaseFusion
from transformers import VisualBertModel
import torch as th
import torch.nn as nn
from ..training.utils import get_value
class VisualBertEncoder(nn.Module):
    def __init__(self, config, vb_cfg):
        super().__init__()
        self.device = th.device(config.device)
        self.visualbert = VisualBertModel.from_pretrained(config.vb_model, config=vb_cfg).to(self.device)
        self.fusion : BaseFusion = get_fusion_module(config.fusion_type).to(self.device)
        self.fusion_type_str = config.fusion_type
        self.sanity_check = config.sanity_check
        self.hidden_size = vb_cfg.hidden_size

        self.vis_dim = config.vis_dim or self.hidden_size
        self.visual_projector = nn.Linear(config.vis_dim, vb_cfg.visual_embedding_dim, bias=False).to(self.device)
        print("vb_cfg.visual_embedding_dim = ", vb_cfg.visual_embedding_dim)
        self.ablation_no_text = get_value(config, "ablation_no_text")
        

    def forward(
            self, 
            input_ids = None, 
            attention_mask = None, 
            visual_embeds = None, 
            visual_attention_mask = None,
    ):
        proj_embeds = self.visual_projector(visual_embeds)
        if self.sanity_check:
            if not self.ablation_no_text:
                out = self.visualbert(
                    input_ids= input_ids,
                    attention_mask=attention_mask,
                    visual_embeds=proj_embeds,
                    visual_attention_mask=visual_attention_mask,
                    return_dict=True
                )
                return out.last_hidden_state, th.cat([attention_mask, visual_attention_mask], dim = 1)
            else: 
                text_embeds = self.visualbert.embeddings.word_embeddings(input_ids)
                pos_ids = th.arange(text_embeds.size(1), device=text_embeds.device).unsqueeze(0)
                pos_embeds = self.visualbert.embeddings.position_embeddings(pos_ids)
                txt_embeds = text_embeds + pos_embeds
                txt_embeds = self.visualbert.embeddings.LayerNorm(txt_embeds)
                txt_embeds = self.visualbert.embeddings.dropout(txt_embeds)
                print("[WARN] Ablation: Text embeddings zeroed (sanity_check).")
                txt_embeds = th.zeros_like(txt_embeds)
                out = self.visualbert(
                    inputs_embeds=txt_embeds,
                    attention_mask=attention_mask,
                    visual_embeds=proj_embeds,
                    visual_attention_mask=visual_attention_mask,
                    return_dict=True,
                )
                fused_mask = th.cat([attention_mask, visual_attention_mask], dim=1)
                return out.last_hidden_state, fused_mask
        else:   
            raise NotImplementedError
            text_embeds = self.visualbert.embeddings.word_embeddings(input_ids)
            pos_ids = th.arange(text_embeds.size(1), device = text_embeds.device).unsqueeze(0)
            pos_embeds = self.visualbert.embeddings.position_embeddings(pos_ids)
            txt_embeds = text_embeds + pos_embeds
            txt_embeds = self.visualbert.embeddings.LayerNorm(txt_embeds)
            txt_embeds = self.visualbert.embeddings.dropout(txt_embeds)
            fused_out = self.fusion(txt_embeds, proj_embeds, attention_mask, visual_attention_mask)
            if isinstance(fused_out, tuple):
                embeds, fused_mask = fused_out
            else:
                embeds, fused_mask = fused_out, None

            encoder_outputs = self.visualbert.encoder(
                embeds,
                attention_mask=fused_mask,
                return_dict=True
            )

            return encoder_outputs.last_hidden_state, fused_mask
