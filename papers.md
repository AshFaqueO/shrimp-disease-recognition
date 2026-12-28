# Papers to cite

Checked = title, authors and venue confirmed from the publisher, arXiv or OpenAlex. Read = how much of the paper has been checked: the full text, only the abstract, or only the title.

## Used our dataset (ShrimpDiseaseImageBD / ShrimpDiseaseBD)
| Paper | Where | Read | Why we cite it |
|---|---|---|---|
| Islam et al., ShrimpDiseaseBD: An image dataset for detecting shrimp diseases in the aquaculture sector of Bangladesh | Data in Brief 60, 111553, 2025. doi 10.1016/j.dib.2025.111553 | full text | The dataset |
| Jone et al., ShrimpXNet | 3ICT 2025. doi 10.1109/3ict68299.2025.11442114, arXiv 2601.00832 | full text | Removes the background; ConvNeXt-Tiny 96.88% |
| Sharma et al., A lightweight deep learning architecture for automatic shrimp disease classification (FeatherNetX) | Sci. Rep. 2026. doi 10.1038/s41598-026-44195-z | full text | Says photos of one shrimp may be in different folds |
| **Juarto and Widianto, Leakage-aware cross-dataset multi-task learning for shrimp disease recognition and biomass estimation** | J. Comput. Theor. Appl. 4(2), 731-748, 2026. doi 10.62411/jcta.17815 | full text | **Closest to ours.** Split this dataset by animal before us. Main score is healthy vs diseased. Leaves a health/photo-session link in this dataset open |
| Truong, Pham, Tran, Enhancing shrimp disease detection via deep learning and data refinement | arXiv 2609.23397, 2026 | full text | Same dataset, enlarged to 4,348 images. **Removes the background from some photos to reduce background shortcuts**, without testing the effect. 96% is a validation score |
| Windarto et al., ShriMP-YOLO | ICITACEE 2026, 312-317. doi 10.1109/icitacee71297.2026.11792515 | abstract | Separate output for BG + WSSV together |
| Thang, Chau, Tran, Zero-shot shrimp disease detection with vision-language models | LNNS, 386-401, 2026. doi 10.1007/978-3-032-31236-5_27 | title | Uses this dataset |
| Qiu et al., SDA-net | Expert Syst. Appl. 333, 134096. doi 10.1016/j.eswa.2026.134096 | title | Cites the dataset; check before using |
| Bui et al., LBP-enhanced attention networks | CCIS, 680-694, 2026. doi 10.1007/978-981-92-8104-6_50 | title | Cites the dataset; check before using |
| Vo, Nguyen, Nguyen, ShrimpGroundNet | CCIS, 94-108, 2026. doi 10.1007/978-981-92-7408-6_7 | title | Cites the dataset; check before using |
| Khiem, Kiet, Bao, Explainable ensemble CNN | LNCS, 82-87, 2026. doi 10.1007/978-981-92-2891-1_7 | title | Cites the dataset; check before using |
| Buyukarikan, Robust shrimp disease detection using ensembles | Aquacult. Eng. 111, 102616, 2025. doi 10.1016/j.aquaeng.2025.102616 | title | Cites the dataset; check before using |

## Background shortcuts and data leakage
| Paper | Where | Read | Why we cite it |
|---|---|---|---|
| Noyan, Uncovering bias in the PlantVillage dataset | arXiv 2206.04374, 2022 | full text | 8 background pixels give 49.0% accuracy |
| Molhi et al., Background bias assessment and mitigation in plant disease detection | IEEE 2026, arXiv 2611.00049 (venue to confirm) | full text | Same problem in plants |
| Xiao et al., Noise or signal: the role of image backgrounds | arXiv 2006.09994, 2020 | full text | Networks use backgrounds |
| Roder and Schweighofer, Automated background swapping | arXiv 2606.32018, 2026 | full text | Closest method to background mixing |
| Tampu, Eklund, Haj-Hosseini, Inflation of test accuracy due to data leakage (OCT) | Sci. Data 9, 580, 2022. doi 10.1038/s41597-022-01618-6 | full text | Why we split by animal |

## Networks and tools
VGG16 (arXiv 1409.1556), ResNet (1512.03385), ConvNeXt (2201.03545), Grad-CAM (doi 10.1007/s11263-019-01228-7).

## Possible extra test photos
A. H. Raju, farm-condition smartphone images of shrimp diseases, Zenodo, 2026, doi 10.5281/zenodo.24557760, CC BY 4.0. 403 photos, 338 used by its author: Healthy 110, BG 38, WSSV 190. No BG+WSSV class. Labels come from farmers, not a laboratory.

Its author names a study we could not find yet: "Explainable Deep Learning for Shrimp Disease Classification with External Validation on Independent Farm Data". Search again before handing in the report.
