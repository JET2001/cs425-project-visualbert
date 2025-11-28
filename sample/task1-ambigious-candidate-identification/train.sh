#!/bin/bash
python train_model.py \
    --train_file "../../data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_train.json" \
    --dev_file "../../data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_dev.json" \
    --devtest_file "../../data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_devtest.json" \
    --teststd_file "../../data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_teststd.json" \
    --result_save_path "results/" \
    --visual_feature_path "../../data/simmc2.1_visual_features.pt" \
    --visual_feature_size 516 \
	--backbone bert --use_gpu --num_epochs 20 \
    --batch_size 4