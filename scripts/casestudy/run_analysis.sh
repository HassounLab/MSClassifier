set -e
S1P=$(ls results/????????_casestudy_mist_hmcnf_s1_eval/preds.pkl)
S2P=$(ls results/????????_casestudy_mist_hmcnf_s2_eval/preds.pkl)
GNPS=data/casestudy_bio/pos/GnpsTable_0_20215191223.txt
echo "S1: $S1P"; echo "S2: $S2P"
echo "=== hmcnf_preds (line 290 APs) ==="
python scripts/casestudy/hmcnf_preds.py --s1_pkl $S1P --s2_pkl $S2P --labels_tsv data/casestudy_bio/mist_pos_manual_annotations_v2/labels.tsv --out_dir results
echo "=== combined_coverage ==="
python scripts/casestudy/combined_coverage.py --s1_pkl $S1P --s2_pkl $S2P --threshold 0.497
echo "=== sample_abundance ==="
python scripts/casestudy/sample_abundance.py --stage 1 --s1_pkl $S1P --s2_pkl $S2P --gnps_table $GNPS --threshold 0.497 --top_n 25 --min_features 5
echo "=== stats ==="
python scripts/casestudy/stats.py --preds_pkl $S1P --gnps_table $GNPS --threshold 0.497
echo "=== focal_class_boxplot ==="
python scripts/casestudy/focal_class_boxplot.py --preds_pkl $S1P --gnps_table $GNPS --out_pdf figures/casestudy_bio_focal_class_boxplot.pdf --out_png figures/casestudy_bio_focal_class_boxplot.png --threshold 0.497
