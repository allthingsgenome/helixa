# Architecture & Preprocessing

`HelixaNet` (originating as GenLab `HybridParmResNeXtCNNFrag` / `run0034_frag`) is a **517,143-parameter** fragment-native hybrid CNN–Transformer engineered specifically for unaligned variable-length promoter fragments.

---

## High-Level Dataflow

```mermaid
flowchart TD
    IN["DNA sequence + 5' CAGTGAT / 3' CACGACG adaptors<br/>Centered zero-padding to 600 bp (4 x 600)"]
    MASK["Valid-Base Mask<br/>mask_bp = (|x|.sum(dim=1) > 0)<br/>log_len = log(valid_len / 600)"]

    subgraph Stem["Multi-Scale Hybrid Stem (k = 7, 11, 15)"]
        S7["HybridStemBranch k=7<br/>24 RC + 24 Dir + Triple-Centered Dinuc Epistasis"]
        S11["HybridStemBranch k=11<br/>24 RC + 24 Dir + Triple-Centered Dinuc Epistasis"]
        S15["HybridStemBranch k=15<br/>24 RC + 24 Dir + Triple-Centered Dinuc Epistasis"]
    end

    POOL1["Masked MaxPool1d (stride 2 -> L=300)<br/>1x1 Conv Projection -> 64 ch"]
    ST1["Stage 1: 2x PreAct Grouped ResNeXt-SE (64 ch, dil=1,2)"]
    DOWN1["Masked Max + Avg Pool (stride 2 -> L=150) -> 96 ch"]
    ST2["Stage 2: 3x PreAct Grouped ResNeXt-SE (96 ch, dil=1,2,4)"]
    DOWN2["Masked Max + Avg Pool (stride 2 -> L=75) -> 128 ch"]
    ST3["Stage 3: 3x PreAct Grouped ResNeXt-SE (128 ch, dil=1,2,4)"]
    TX["Asymmetric Relative-Position Transformer + SwiGLU<br/>(4 heads, 75 tokens, strict key-padding mask)"]
    RO["Mask-Aware Multi-Query Cross-Attention Readout<br/>(8 queries x 24 + masked max/mean + log_len)"]
    CAL["Per-Fold Affine Calibration<br/>y_hat = cal_a * (raw * y_std + y_mean) + cal_b"]

    IN --> MASK
    IN --> S7 & S11 & S15
    S7 & S11 & S15 --> POOL1
    MASK --> POOL1
    POOL1 --> ST1 --> DOWN1 --> ST2 --> DOWN2 --> ST3 --> TX --> RO --> CAL
    MASK --> RO
```

---

## Core Design Principles

### 1. Exact Sequence Wrapping & Zero-Padding Parity
Every input DNA fragment `seq` is wrapped with the GSE301246 plasmid adaptors before encoding:
- **5′ adaptor:** `CAGTGAT`
- **3′ adaptor:** `CACGACG`
- **Truncation:** `(adaptor_5p + seq + adaptor_3p)[:600]`
- **Base encoding:** `A=0`, `C=1`, `G=2`, `T=3`, `N/IUPAC/pad=4`
- **Zero padding:** Code `4` maps strictly to `[0.0, 0.0, 0.0, 0.0]` (never `[0.25, 0.25, 0.25, 0.25]`), centered at inference and randomly shifted inside the 600 bp canvas during training for shift invariance.

### 2. Multi-Scale Hybrid Stem with Triple-Centered Dinucleotide Epistasis
Three parallel motif banks (`k = 7, 11, 15`, 48 channels each) split channels 50/50 between:
- **Bidirectional RC-shared filters** (`max(act(fwd), act(rev_comp))`) capturing orientation-agnostic TF motifs (e.g., E-box, CRE, NRF1).
- **Strand-directional filters** capturing orientation-sensitive core promoter motifs (e.g., TATA-box, Initiator/YY1, directional ETS/SP1).

Each branch adds a **dinucleotide epistasis convolution** over the 16 adjacent dinucleotide channels (`16 × (k - 1)`), projected via triple-centering across base-1, base-2, and spatial dimensions so the epistasis tensor is strictly orthogonal to additive mononucleotide PWM weights. Stem activations split 50/50 between capped Koo–Ploenzke exponential (`exp` up to 3.5 with smooth linear continuation) and `SiLU`.

### 3. Strictly Mask-Aware Dilated ResNeXt-SE Trunk
Unlike unmasked CNNs where zero-padded flanks can corrupt negative activations during pooling and Squeeze-and-Excitation (SE), every downsampling step (`600 → 300 → 150 → 75`) and every `PreActGroupedResNeXtSEBlock` propagates an explicit binary valid-token mask:
- Masked max-pooling fills padded tokens with `-1e4` before pooling and zeros empty bins afterward.
- Masked average-pooling normalizes strictly by the valid-token count in each window.
- SE global pooling computes masked mean and masked max strictly over valid positions.

### 4. Asymmetric Relative-Position Transformer & Multi-Query Readout
At `L/8 = 75` tokens (`d_model = 128`), a Pre-LN Transformer block with **asymmetric learned relative position biases** (`2*75 - 1 = 149` offsets per head) and a SwiGLU feed-forward network models long-range directional motif-pair interactions (such as TATA–Inr or SP1–YY1 spacing). Padded keys are strictly masked out in float32 softmax logits.

Finally, `MaskAwareMultiQueryReadout` applies 8 learned cross-attention queries (`d_cross = 64`, `out_per_query = 24`) concatenated with masked global max pooling, masked global mean pooling, and `log(valid_len / 600)` into a compact LayerNorm + SiLU MLP head.

### 5. Per-Fold Calibration & Ensembling
During training, targets are z-scored (`(y - y_mean) / y_std`) and optimized with the hybrid objective:

$$\mathcal{L}(\hat{y}, y) = \text{SmoothL1}_{\beta=0.5}(\hat{y}, y) + 0.15 \cdot \bigl(1 - r(\hat{y}, y)\bigr)$$

After training with Exponential Moving Average (EMA) weights and BatchNorm resynchronization, each fold fits a bounded affine calibration `(cal_a, cal_b)` on its validation split (`slope ∈ [0.90, 1.25]`):

$$\hat{y}_{\text{cal}} = a \cdot (\hat{y}_{\text{raw}} \cdot \sigma_y + \mu_y) + b$$

The 5-fold ensemble prediction is the arithmetic mean of calibrated fold predictions, and `prediction_std` / `delta_std` quantify cross-fold epistemic uncertainty.
