# Dataset inventory and use

The recursive inventory on 2 December 2026 found three roots under `E:/datasets`. The table identifies what was verified on the mounted source and its intended inferential role.

| Local source | Integrity and annotations | Use |
|---|---|---|
| `inat_comp` | iNaturalist 2021 Mini Training Split metadata and all 500,000 named files present. There are exactly 50 annotated files for each of 10,000 species. The source supplies taxonomy, creator and individual license IDs. The full inventory verifies name coverage and 200 sample decodes. The selected research subset adds exact file and pixel hashes and near-duplicate screening. | Visual constituent geometry across species pair difficulty, with a family-disjoint reserve. This split measures predicate inference and differs from the original classification test. |
| `mpi3d` | `mpi3d_realistic.npz` contains 1,036,800 images with shape 64×64×3. The ZIP member CRC was checked end to end. Uncompressed storage supports read-only random access without extracting another 12.7 GB archive. The index order matches the publisher's documented factor dimensions. | A controlled setting where relevant factors occupy the same image. This is the realistic rendered variant. |
| `CURI` | 50,000 PNGs paired by filename with 50,000 scene-graph JSON files. All filenames carry `ADHOC_train`, and all 256 inspected scenes say `train`. Scene metadata supplies shape, material, color, size, pixel position and relations. The official hypothesis lists and split episode files are absent. | Custom paired binding probe on local scenes. No official CURI benchmark scores are possible from these files alone. |

The iNaturalist manifest identifies seven image licenses. Counts are 26,254 CC BY, 446,192 CC BY-NC, 7,536 CC BY-NC-ND, 6,819 CC BY-NC-SA, 9,002 CC0, 460 CC BY-ND and 3,737 CC BY-SA. Materials from that source can be reproduced locally using identifiers and hashes. The release plan uses numerical receipts and no redistributed dataset images. MPI3D lists CC BY 4.0, and the official CURI repository lists CC BY-NC 4.0. [iNaturalist source](https://github.com/visipedia/inat_comp/blob/master/2021/README.md) · [MPI3D source](https://github.com/rr-learning/disentanglement_dataset) · [CURI source](https://github.com/facebookresearch/productive_concept_learning)

The requested Food-101, CIFAR-100, DTD, Oxford Flowers, Bongard-OpenWorld and Bongard-RWR source material is already present in the existing research caches on `D:/hf`. The previous receipts record the pinned files and scope. No separate ObjectNet, CLEVR, Bongard-HOI or real MPI3D trees were found under `E:/datasets`. The public CURI archive is roughly 200 GB after decompression, and the local scene subset permits a narrower binding experiment without duplicating that archive.

[Inventory script](datasets.py) · [Machine-readable inventory](dataset_inventory.json)
