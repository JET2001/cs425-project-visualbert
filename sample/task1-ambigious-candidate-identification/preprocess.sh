#!/bin/bash

mkdir -p ../../data/ambiguous_candidates

python format_ambiguous_candidates_data.py \
	--simmc_train_json "../../data/simmc2.1_dials_dstc11_train.json" \
	--simmc_dev_json "../../data/simmc2.1_dials_dstc11_dev.json" \
	--simmc_devtest_json "../../data/simmc2.1_dials_dstc11_devtest.json" \
	--scene_json_folder "../../data/public/" \
    --simmc_teststd_json "../../data/simmc2.1_dials_dstc11_teststd_public.json" \
	--ambiguous_candidates_save_path "../../data/ambiguous_candidates/"