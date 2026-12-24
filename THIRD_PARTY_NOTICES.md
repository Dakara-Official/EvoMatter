# Third-Party Notices, Licenses & Citations

EvoMatter's original source code, native accelerator kernels (`engines/`), scientific workflows (`science/`, `workflows/`), documentation, and verification suites are licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

Third-party software dependencies, datasets, and architectural patterns adapted or referenced by EvoMatter retain their own respective licenses and copyrights as detailed below. No third-party license terms are altered or superseded by `LICENSE`.

---

## 1. Upstream Repositories Adapted or Depended Upon

| Project | Upstream Repository / Ref | License | Copyright Notice | Relationship & Modifications in EvoMatter |
|---|---|---|---|---|
| **Humanize (`hmz`)** | [humanfia/humanize](https://github.com/humanfia/humanize) (`2abdfa2`) | **Apache-2.0** | `Copyright 2026 Zijian Zhang` / `Humanfia` | External optional runtime dependency (`hmz>=0.4.5` in `pyproject.toml`). EvoMatter authors 9 original Flowverse workflows (`workflows/`) and `Outworlder` HTML `Face` (`workflows/dual_swarm_root/review_face.html`) targeting the public `hmz.flows` API. |
| **NVlabs KDA** | [NVlabs/kda](https://github.com/NVlabs/kda) (`12af792`) | **Apache-2.0** | `Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.` | Adapted architectural patterns (clean-room re-implemented and modified for DPA4C MLIP/MD and multi-chip Ascend/MUSA/CUDA): isolated cell staging (`launcher/stage_cells.py`, `launcher/cellctl.sh`), `tightened()` filesystem fence (`launcher/launch.py`), 5-stage judge & graph input rebind (`src/evomatter/judge/five_stage.py`), EDA/KDA workflow topologies (`workflows/swarm_a_*`), and modular `SKILL.md` conventions (`skills/`). |
| **RSIBench-Infra** | [GenSI-THUAIR/RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra) (`bb77cf1`) | **MIT** | `Copyright (c) 2026 RSIBench contributors` | Adapted verification mechanisms (clean-room re-implemented and modified for DPA4C cross-chip optimization): Deliver-Before-Optimize atomic OCI whitebox layer packager (`src/evomatter/delivery/oci_layer.py`), analytical Speed-of-Light (SOL) Roofline scorer (`src/evomatter/judge/sol_scorer.py`), and dual-track GRM `succ_quality` / `fail_blame` judge (`src/evomatter/judge/grm_rubric.py`). **Note**: Zero RSIBench-Infra benchmark task instructions, solutions, or evaluation transcripts are included in this repository. |
| **EvoScientist** | [EvoScientist/EvoScientist](https://github.com/EvoScientist/EvoScientist) (`459cc4f`) | **Apache-2.0** | `Copyright 2026 EvoScientist` | Adapted autonomous-science memory & grading patterns (clean-room re-implemented and modified for computational materials science & MD): file-backed `ObservationGraphStore` (`src/evomatter/memory/observation_graph.py`), `AutoSkills` distiller (`src/evomatter/memory/autoskills.py`), dual-mode PLAN/REFLECTION discovery flows (`workflows/swarm_b_*`), and independent 6-criterion `PhysicsRubricGrader` (`src/evomatter/judge/physics_rubric.py`). |

### Statement of Modifications (Apache-2.0 Section 4(b))
All files listed under EvoMatter above were written specifically for the 118-element DPA4C interatomic potential, heterogeneous domestic/CUDA accelerators (Huawei Ascend 910 Ascend C, Moore Threads MTT S5000 MUSA, NVIDIA CUDA/Triton), and molecular dynamics statistical validation. They carry prominent module-level attribution docstrings noting the upstream patterns adapted and are substantially modified from any upstream reference implementation.

---

## 2. Scientific Datasets & Model Architecture Attribution

### 2.1 Zenodo Record 18902499 (`Li6PS5Cl` / Argyrodite PBEsol DFT Dataset)
- **Dataset**: *Training data and models for molecular dynamics of Li6PS5Cl*
- **Author**: A. Poletayev (2026)
- **DOI / Source**: `https://doi.org/10.5281/zenodo.18902499` (`https://zenodo.org/records/18902499`)
- **License**: **Creative Commons Attribution 4.0 International (CC-BY-4.0)** — `https://creativecommons.org/licenses/by/4.0/`
- **Usage & Modifications**: Raw Zenodo DFT files (`266.2 MB`) are **not** redistributed in this repository. Our converter [science/datasets/prepare_li6ps5cl.py](science/datasets/prepare_li6ps5cl.py) downloads the dataset on demand from Zenodo and splits trajectories chronologically (80% Train / 10% Val / 10% Held-out Test) into DeepMD numpy arrays for leakage-free finetuning and evaluation.

### 2.2 DeePMD-kit / DPA Architecture Family (Literature Reference Only)
- **Reference**: [deepmodeling/deepmd-kit](https://github.com/deepmodeling/deepmd-kit) (`LGPL-3.0`)
- **Scope Clarification**: EvoMatter does **not** vendor, link against, or redistribute any `deepmd-kit` source code or binaries. All forward/backward force evaluators (`engines/common/dpa4c_analytic_engine.py`, `engines/ascend_cann/*.asc`, `engines/nvidia_cuda/triton_dpa4c_kernel.py`) are standalone clean-room implementations of the DPA4C mathematical formulation. We gratefully cite the DeePMD-kit and DPA literature below.

### 2.3 Core Runtime & Tooling Dependencies
- **NumPy** (`BSD-3-Clause`), **Pydantic** (`MIT`), **Pytest** (`MIT`), **PyTorch** (`BSD-3-Clause`), **OpenAI Triton** (`MIT`), **Node.js** (`MIT`).

---

## 3. Recommended Citations (BibTeX)

If you use or build upon EvoMatter, please also cite the foundational upstream frameworks, benchmarks, and datasets that made it possible:

```bibtex
@article{liu2026humanize,
  title   = {Humanize: Judgement Engineering for Agentic Coding},
  author  = {Sihao Liu and Ligeng Zhu and Zijian Zhang and Dongyun Zou and Zhengyang Zhang and Changye Li and Song Bian and Song Han and Tony Nowatzki},
  journal = {arXiv preprint arXiv:2610.08900},
  year    = {2026},
  doi     = {10.48550/arXiv.2610.08900},
  url     = {https://github.com/humanfia/humanize}
}

@misc{wu2026rsibenchinfra,
  title        = {RSIBench-Infra: Evaluating AI Agents on Real, Production-Scale Infrastructure Optimization},
  author       = {Hanlin Wu and Yifei Wang and Zhicheng Cai and Huan-ang Gao and Wei-Ying Ma and Ya-Qin Zhang and Jingjing Liu and Mingxuan Wang and Hao Zhou},
  year         = {2026},
  howpublished = {\url{https://rsibench-infra.github.io/}},
  url          = {https://github.com/GenSI-THUAIR/RSIBench-Infra}
}

@article{evoscientist2026,
  title   = {EvoScientist: Towards Multi-Agent Evolving AI Scientists for End-to-End Scientific Discovery},
  author  = {Yougang Lyu and Xi Zhang and Xinhao Yi and Yuyue Zhao and Shuyu Guo and Wenxiang Hu and Jan Piotrowski and Jakub Kaliski and Jacopo Urbani and Zaiqiao Meng and Lun Zhou and Xiaohui Yan},
  journal = {arXiv preprint arXiv:2603.08127},
  year    = {2026},
  url     = {https://github.com/EvoScientist/EvoScientist}
}

@misc{nvlabs2026kda,
  title        = {KDA: Kernel Development Agent},
  author       = {{NVIDIA Corporation \& Affiliates}},
  year         = {2026},
  howpublished = {\url{https://github.com/NVlabs/kda}}
}

@dataset{poletayev2026li6ps5cl,
  author    = {Poletayev, Andrey},
  title     = {Training data and models for molecular dynamics of Li6PS5Cl},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18902499},
  url       = {https://doi.org/10.5281/zenodo.18902499}
}

@article{Wang_ComputPhysCommun_2018_v228_p178,
  author  = {Wang, Han and Zhang, Linfeng and Han, Jiequn and E, Weinan},
  title   = {{DeePMD-kit: A deep learning package for many-body potential energy representation and molecular dynamics}},
  journal = {Computer Physics Communications},
  volume  = {228},
  pages   = {178--184},
  year    = {2018},
  doi     = {10.1016/j.cpc.2018.03.016}
}
```

---

## 4. Verbatim Upstream License Texts

### 4.1 MIT License (`GenSI-THUAIR/RSIBench-Infra`)

```text
MIT License

Copyright (c) 2026 RSIBench contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 4.2 Apache License, Version 2.0 (`NVlabs/kda`, `EvoScientist/EvoScientist`, `humanfia/humanize`)

Applicable Copyright Notices:
- `NVlabs/kda`: `Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`
- `EvoScientist/EvoScientist`: `Copyright 2026 EvoScientist`
- `humanfia/humanize`: `Copyright 2026 Zijian Zhang` / `Humanfia`

```text
Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS
```
