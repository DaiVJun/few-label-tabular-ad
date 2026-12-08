# Few-Label Anomaly Detection in Tabular Data

**Built with PriorLabs-TabPFN**

This archive accompanies graduate thesis research on detecting anomalies in tabular data with only a few labeled anomalies and an unlabeled reference set. The experiments compare methods based on TabPFN and TabICL and study how detection quality changes when the unlabeled reference set contains anomalies.

## Source archive

`attempts/` contains Python source snapshots from attempts 002, 003, and 004. The scripts cover task construction, model scoring, calibration, and evaluation with average precision and AUROC. Some scripts depend on benchmark data, model weights, configurations, and shared modules from the original research environment. References to private Git revisions use placeholders.

Third-party terms are preserved in `licenses/`.
