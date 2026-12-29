# Chapter 66: Diffusion Transformers (DiT): The Architecture Behind Modern Image and Video Generators

## ELI5 (the one-minute version)

Imagine a huge mosaic made of 256 small square tiles. Someone has spilled sand over it, so every tile is covered by a different amount of sand. Your job is to clean it, and the amount of sand is written on a card ("the card says: very sandy" or "almost clean"). A second card says what the mosaic is supposed to show ("a golden retriever").

The old way to organise the cleaning crew was a team of specialists who each look at a small neighbourhood of tiles and pass notes to the next neighbourhood, up and down a ladder of zoom levels. That works, but the crew is built in a very special, hand-crafted way.

The new way is a plain meeting room. Every tile gets one person. In each round of the meeting every person looks at every other person's tile and updates their own tile a little. In every round, a loudspeaker reads out the two cards, and each person is told: "make your adjustments gentler or stronger, depending on the cards". At the very start of training, the loudspeaker's volume knob is turned to zero. So in round one nobody changes anything at all, and the crew learns, step by step, how loud to turn the knob.

That is a Diffusion Transformer: a standard transformer (the architecture behind chatbots) used to clean noise out of an image, where the conditioning (how noisy, which class) is delivered through knobs that start at zero.

**What problem did the authors have?** Every strong image diffusion model used a convolutional "U-Net" backbone, a design nobody had shown to be necessary. Transformers had won in language and many other areas because they scale predictably, and the authors asked: can a plain transformer replace the U-Net, and does it scale?

## Where the analogy breaks

The meeting-room picture gets three things right: every tile ("token") talks to every other tile, the same people are reused in every round, and the two cards reach everybody the same way. It hides three things. First, the tiles are not squares of the picture itself but squares of a compressed "latent" version made by a separate network (the VAE). Second, the loudspeaker does not give everyone the same instruction: it sends a different shift, scale and gate number to each of the 1152 feature channels, but the same numbers to every tile. Third, nobody cleans all the sand in one go: the whole meeting is repeated many times, each time removing a little noise (250 repeats in the paper's headline sampling setup).

## What you need first

- **Chapter 28 (diffusion models and score matching).** The forward noising formula, why predicting the noise is a regression target, and classifier-free guidance. The DiT paper recaps these in one page and assumes you know them.
- **Chapter 29 (transformers and attention).** Tokens, self-attention, multi-head attention, the residual stream and the MLP part of a block. DiT adds almost nothing to this.
- **Chapter 31 (variational inference and the ELBO) and Chapter 23 (latent variable models).** The VAE that turns an image into a small latent, and the KL term used to train the learned variance.
- **Chapter 58 (flow matching and rectified flow).** The modern alternative training target (velocity along straight lines). DiT can be trained with it unchanged; the end of this chapter explains what stays and what changes.
- **Chapter 54 (FlashAttention) and Chapter 52 (KV cache).** Useful for the cost discussion: DiT attends over image tokens, with no cache, because every denoising step reprocesses all tokens.

## The backstory

Diffusion models (Chapter 28) generate by learning to remove noise. The network $\epsilon_\theta$ takes a noisy picture and the noise level and predicts which noise was added. The paper says that since Ho et al. the backbone has been a convolutional U-Net inherited from PixelCNN++: mostly ResNet blocks, with "additional spatial self-attention blocks" sprinkled in at low resolution, and adaptive normalisation layers to inject conditioning [1, 2]. The authors note that the high-level design "has largely remained intact" [1].

The paper's stated aim is "to demystify the significance of architectural choices in diffusion models". Their claim, in their words: "the U-Net inductive bias is not crucial to the performance of diffusion models, and they can be readily replaced with standard designs such as transformers" [1]. Why would that matter? A standardised architecture inherits tools, training recipes and scaling behaviour from every other area where transformers are used.

Two earlier ideas set the stage. **Latent diffusion** (Rombach et al., the Stable Diffusion recipe [3]) trains the diffusion model not on pixels but on the compact output of a frozen autoencoder, which the paper says gives good performance "while using a fraction of the Gflops of pixel space diffusion models like ADM" [1, 4]. **Vision Transformers (ViT)** cut an image into patches and feed them as tokens [5]. DiT is the marriage of the two: a ViT operating on latent patches, conditioned through adaptive layer norm.

The paper's second move is a way of measuring. Parameter counts are poor proxies for complexity of image models, they argue, because they ignore image resolution, so the whole scaling story is told in **Gflops of one forward pass**.

## The core idea in plain words

```
image 256x256x3
  | VAE encoder (frozen), 8x smaller
  v
latent z 32x32x4, plus noise at step t
  | cut into 2x2 patches
  v
256 tokens (16 numbers each)
  | linear layer to width d, add positions
  v                      [t, class y]
N x DiT block <---- c ------+
  | attention + MLP, modulated by c,
  | gates start at 0
  v
linear: each token -> 2x2x8 numbers
  | rearrange
  v
noise map 32x32x4 + variance map 32x32x4
```

Three design questions make up the whole paper:

1. How many tokens? Set by the **patch size** $p$.
2. How big is the transformer? Set by **depth, width and heads** (S, B, L, XL).
3. How do the noise level and class get into the transformer? Four **block variants**: in-context tokens, cross-attention, adaLN, adaLN-Zero.

The answer: adaLN-Zero wins on quality and is the cheapest in compute, and what predicts quality is Gflops, whichever way you obtain them: bigger transformer or more tokens.

{{diagram:66_dit_full|The full Diffusion Transformer: noised latent to patch tokens to N adaLN-Zero blocks to noise and covariance prediction. Tap any block; the dashed line is the conditioning c.}}

## Walking through the diagram, layer by layer

1. **Training image.** An ImageNet photo of $256\times256\times3=196{,}608$ numbers with a class label (1000 classes). At sampling time this box does not exist.
2. **VAE encoder (frozen).** A pre-trained convolutional VAE from Stable Diffusion [1, 3] shrinks height and width by 8, giving $32\times32\times4=4{,}096$ numbers, a 48x reduction. The paper never trains it; all DiT experiments live in this "$\mathcal Z$-space".
3. **Noised latent.** We pick a random step $t\in\{1,\dots,1000\}$ and mix the clean latent with Gaussian noise. This is the picture the transformer must clean. The paper keeps ADM's schedule: 1000 steps with a linear variance schedule from $10^{-4}$ to $2\times10^{-2}$ [1, 4].
4. **Patchify.** The $32\times32$ grid is cut into non-overlapping $p\times p$ squares. Each square (all 4 channels) is flattened and passed through one shared linear layer to width $d$. With $p=2$ that gives 256 tokens. The paper tests $p=2,4,8$.
5. **Position embedding.** Standard ViT sine-cosine (fixed) positions are added, so the transformer knows where every patch sits.
6. **Conditioning embedding.** The step $t$ goes through a 256-dimensional frequency embedding and a two-layer MLP (SiLU) of width $d$. The class label is looked up in an embedding table that also contains a learned "null" label for guidance. For adaLN-style blocks the paper feeds the sum of the two embeddings onward. This vector $c$ goes to every block and the final layer.
7. **N DiT blocks.** The compute. Each block is a ViT block (attention, then MLP) in which both layer norms are made adaptive, and each branch is gated. Expanded in the next diagram.
8. **Final layer.** One more adaptive layer norm, then a linear map from $d$ to $p\cdot p\cdot2C$ numbers per token. The paper initialises this linear layer to zeros.
9. **Rearrange.** The inverse of patchify: tokens go back to the positions of their patches, giving a $32\times32\times8$ map.
10. **Noise and covariance prediction.** The first 4 channels are the predicted noise $\hat\epsilon$, the last 4 a learned diagonal covariance $\hat\Sigma$ (the paper follows Nichol and Dhariwal [6]).
11. **Training loss.** Mean squared error on the noise, and the full variational KL term for the covariance. The VAE gets no gradient.
12. **Sampling.** Start from pure noise, run the network repeatedly, step by step lowering the noise, and finally decode with the VAE decoder. With guidance each step uses two network passes.

**How the pieces fit together.** One training step for one image: encode to a $32\times32\times4$ latent, pick $t$, add noise, cut into 256 tokens, run 28 blocks (each told the noise level and the class via $c$), turn each token back into a $2\times2$ patch of noise estimate plus variance estimate, and compare with the true noise. Because the whole network is tokens in, tokens out with a fixed width, it can be made deeper, wider or given more tokens, and the paper studies exactly those three dials.

## The math, simplified

### The diffusion recipe DiT relies on

Paper notation (Section 3.1 of [1], the standard DDPM forward process of [2]). A clean latent $z$ is noised by

$$\begin{aligned}
q(x_t\mid x_0) &= \mathcal N\!\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)\mathbf I\big),\\
x_t &= \sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon_t,\qquad \epsilon_t\sim\mathcal N(0,\mathbf I).
\end{aligned}$$

(In DiT the "image" $x_0$ is the VAE latent.)

**Reading it like a sentence:**

- $\bar\alpha_t$ is a fixed number that falls from almost 1 (clean) to almost 0 (pure noise) as $t$ goes from 1 to 1000.
- $\sqrt{\bar\alpha_t}$ is how much signal is kept; $\sqrt{1-\bar\alpha_t}$ is how much noise is mixed in. Their squares add to 1, so the total variance stays constant.
- Remove the noise term and nothing is destroyed; remove the signal term and you get pure static.
- Shape check: $x_0$, $\epsilon_t$ and $x_t$ all have shape $(32,32,4)$ in the paper's setting.

**In numbers.** With the paper's linear schedule from $10^{-4}$ to $0.02$ over 1000 steps the script finds $\bar\alpha_{100}=0.8970$, $\bar\alpha_{500}=0.0786$, $\bar\alpha_{1000}=0.00004$. Take a toy latent $x_0=(1,-1)$ and noise $\epsilon=(0.5,0.5)$ at $t=500$: signal weight $\sqrt{0.0786}=0.2803$, noise weight $\sqrt{0.9214}=0.9599$, so $x_t=(0.2803+0.4800,\ -0.2803+0.4800)=(0.7603,\ 0.1996)$. In plain words: by step 500 the original contribution is only 28% of the magnitude and the noise dominates. At $t=1000$ the signal weight is $0.0064$: essentially pure noise, which is where sampling starts.

### The training target

$$\mathcal L_{\text{simple}}(\theta)=\big\|\epsilon_\theta(x_t)-\epsilon_t\big\|_2^2 .$$

The paper trains $\epsilon_\theta$ with this loss and the covariance $\Sigma_\theta$ with the full variational bound $\mathcal L=-p(x_0\mid x_1)+\sum_t D_{KL}\big(q^*(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)$, following Nichol and Dhariwal [6].

**Reading it like a sentence:**

- Predict the noise that was added; the penalty is the squared distance to the truth, summed over all positions.
- The KL term compares the true reverse step with the model's Gaussian reverse step; it is the only place that trains the variance head.
- Without the variance head the paper's setup would fall back to a fixed variance; learning it is cheap because it is just more output channels.

**In numbers.** True noise at two positions $(0.5,0.5)$, prediction $(0.3,0.9)$: squared errors $0.04$ and $0.16$, loss $0.20$. A perfect predictor has loss 0; a predictor that outputs 0 everywhere has loss equal to $\|\epsilon\|^2$, which for standard normal noise in 4096 latent numbers is about 4096 (each number contributes 1 on average). Training drives the loss from that scale downward.

### Classifier-free guidance

$$\hat\epsilon_\theta(x_t,c)=\epsilon_\theta(x_t,\emptyset)+s\cdot\big(\epsilon_\theta(x_t,c)-\epsilon_\theta(x_t,\emptyset)\big),\qquad s>1 .$$

**Reading it like a sentence:**

- Run the model twice: once told the class $c$, once told "no class" ($\emptyset$, a learned null embedding). The difference is the direction that makes the image more class-like.
- $s=1$ is plain sampling (the paper notes this [1]); larger $s$ pushes harder along that direction.
- During training the class is randomly replaced by the null embedding so the same network can do both.
- The paper reports that larger scales raise visual fidelity and lower diversity (its Appendix B [1]). Classifier-free guidance itself is due to Ho and Salimans [7].

**In numbers.** Take one position with unconditional prediction $0.2$ and conditional prediction $0.6$. At $s=1$ the result is $0.6$; at $s=1.5$ it is $0.2+1.5\cdot0.4=0.8$; at $s=4$ it is $1.8$. The paper's headline FID of 2.27 uses a scale of 1.5; at 1.25 it is 3.22 and without guidance 9.62 (their Table 2, 256 x 256) [1]. A paper detail worth knowing: guidance was applied only to the first three of the four latent channels [1], and the appendix says three-channel guidance at scale $1+x$ is roughly four-channel guidance at scale $1+\tfrac34x$. For $x=0.5$ that is $1.375$, which gave FID 2.20 in their check.

### Patchify and the token count

$$T=\Big(\frac{I}{p}\Big)^2 .$$

Here $I\times I\times C$ is the latent and $p\times p$ the patch. Each token starts with $p\cdot p\cdot C$ numbers and is linearly embedded to width $d$.

**Reading it like a sentence:**

- Cut a side of $I$ cells into pieces of length $p$: that gives $I/p$ pieces per side and the square of that many patches.
- Halve $p$ and $T$ quadruples; the paper's Figure 4 says exactly this.
- The embedding layer is the only place where $p$ shows up in the parameter count, so $p$ barely changes the size of the model, but it changes the compute a lot.

**In numbers.** The paper's $256\times256$ images give $I=32$: $p=8$ gives $16$ tokens, $p=4$ gives $64$, $p=2$ gives $256$. The $512\times512$ model has $I=64$ and $p=2$: $32^2=1024$ tokens. For DiT-XL/2 the patch embedding is a map from $2\cdot2\cdot4=16$ numbers to $d=1152$: $16\cdot1152=18{,}432$ weights, a rounding error next to the roughly $675$ million parameters of the whole model (our count, below). In plain words: patch size is a compute dial, not a model-size dial.

### What one forward pass costs: Gflops

The paper reports Gflops [1]; below is our own derivation that reproduces its numbers (we count one multiply-add as one flop, which is what matches the paper's table).

Per block and per image, with $T$ tokens and width $d$ (every token passes through the same weight matrices):

$$\begin{aligned}
\text{projections}&:\ 4Td^2,\\
\text{MLP}&:\ 8Td^2,\\
\text{attention}&:\ 2T^2d,\\
\text{block}&\approx 12Td^2+2T^2d .
\end{aligned}$$

Where the pieces come from: the query, key, value and output projections are four $d\times d$ matrices, $T\cdot4d^2$; the MLP has two matrices of shape $d\times4d$ and $4d\times d$, $T\cdot8d^2$; the score matrix $QK^\top$ and the mixing $PV$ each cost $T^2d$.

**Reading it like a sentence:**

- Every token passes through the same weight matrices, so projection and MLP cost grow linearly with $T$ and with $d^2$.
- Only the attention scores grow with $T^2$, because every token meets every other token.
- Multiply by the $N$ blocks and add the small patchify, final layer and conditioning pieces to compare with the paper.
- The adaLN modulation costs $6d^2$ once per image per block, not per token, hence negligible.

**In numbers.** DiT-XL/4 has $T=64$, $d=1152$, $N=28$: per block $12\cdot64\cdot1152^2=1.019\times10^9$ plus $2\cdot64^2\cdot1152=9.4\times10^6$, about $1.029\times10^9$; times 28 gives $28.8$ G, and with the other small pieces the script gets $29.04$ G against the paper's $29.1$. For XL/2 with $T=256$ the script gets $118.62$ G against the paper's $118.6$. The ratio is $4.08$ for a $4\times$ increase in tokens: almost perfectly linear in $T$, because at $T=256$ the attention scores add only $T/(6d)=3.7\%$ on top of the projection and MLP cost (at $T=1024$ they add $14.8\%$). The 512 x 512 model gets $524.5$ G from our formula against the paper's $524.6$. In plain words: doubling the image side at the same patch size (4x the tokens) costs 4.4x, not the 16x you would get if every cost grew with $T^2$.

### The four ways to feed in conditioning

The paper compares four block designs, all on DiT-XL/2, with Gflops as stated [1]:

| Block | How $t$ and $c$ enter | Gflops (paper) |
|---|---|---|
| In-context | two extra tokens appended to the sequence | 119.4 |
| Cross-attention | a separate length-2 sequence, extra attention layer | 137.6 |
| adaLN | scale and shift regressed from $t+c$ | 118.6 |
| adaLN-Zero | adaLN plus gates $\alpha$ initialised to zero | 118.6 |

In numbers: cross-attention costs $137.6/118.6-1=16\%$ more (the paper says roughly 15%), in-context costs $0.7\%$ more. adaLN-Zero is both the cheapest and the best: at 400K training iterations "the FID achieved with the adaLN-Zero model is nearly half that of the in-context model" [1], and it clearly beats plain adaLN, so initialisation matters.

### The adaLN-Zero block

First the picture of one block; the formulas follow right after the walk-through.

{{diagram:66_adaln_zero_block|One DiT block with adaLN-Zero: the conditioning vector c is turned into shift, scale and gate for the attention branch and for the MLP branch. The gates start at zero.}}

**Walking through the block, layer by layer.**

1. **Token vectors.** $(T,d)$ numbers enter; one copy goes into the first norm, one copy rides the left dashed skip path.
2. **Conditioning vector.** $c$ (size $d$) is built once from $t$ and the class; every block reads the same $c$.
3. **Conditioning MLP.** SiLU and one linear layer give $6d$ numbers, split into the six vectors shift/scale/gate times two. Each block has its own such layer. It starts at zero.
4. **LayerNorm.** Every token is normalised, with no learned scale of its own.
5. **Modulate.** Scale ($1+\gamma_1$) and shift ($\beta_1$) from $c$ re-colour the normalised tokens; the same numbers for every token.
6. **Attention.** Ordinary multi-head self-attention over the $T$ patch tokens.
7. **Gate $\alpha_1$.** The attention output is multiplied per channel by a number that is 0 at the start.
8. **Residual add.** Gated output plus the untouched input from the skip path.
9. **LayerNorm, 10. Modulate.** Same idea for the MLP branch with its own $\gamma_2,\beta_2$.
11. **MLP.** Two linear layers with hidden width $4d$ and GELU.
12. **Gate $\alpha_2$, 13. Residual add.** Gate, then add to the stream.
14. **Output.** $(T,d)$ again, ready for the next block.

The block is the usual pre-norm ViT block plus three kinds of numbers coming from outside: shift, scale and gate.

Paper notation: the conditioning MLP regresses dimension-wise scale and shift $\gamma,\beta$ for each layer norm and, in the zero variant, gates $\alpha$ applied right before each residual connection. In the released code (which we read to pin the exact form) the six vectors are produced at once:

$$\begin{aligned}
(\beta_1,\gamma_1,\alpha_1,\beta_2,\gamma_2,\alpha_2) &= \mathrm{Linear}\big(\mathrm{SiLU}(c)\big)\in\mathbb R^{6d},\\
x_{\text{mid}} &= x+\alpha_1\odot \mathrm{Attn}\big(\mathrm{LN}(x)\odot(1+\gamma_1)+\beta_1\big),\\
x' &= x_{\text{mid}}+\alpha_2\odot \mathrm{MLP}\big(\mathrm{LN}(x_{\text{mid}})\odot(1+\gamma_2)+\beta_2\big).
\end{aligned}$$

Here $\odot$ multiplies each channel of every token by the same per-channel number. The $(1+\gamma)$ form and the order shift/scale/gate come from the released code, not from the paper text, which only calls the parameters $\gamma,\beta,\alpha$.

**Reading it like a sentence:**

- $c$ is the conditioning vector of width $d$. A single linear layer turns it into $6d$ numbers: a shift, a scale and a gate for each of the two branches.
- The layer norm has no learned scale of its own; the conditioning supplies it.
- $(1+\gamma)$ means "$\gamma=0$ leaves the normalised values unchanged".
- $\alpha$ decides how much of the branch is added back to the stream. Remove the gates and the block always adds a full-strength branch from step one.
- The same $c$ is used for every token, so these layers apply one function to all positions, which the paper notes is the only conditioning mechanism restricted this way.
- Shape check: $c:(d)$; the six outputs $(d)$ each; broadcast over $T$ tokens; $x,x_{\text{mid}},x':(T,d)$.

**In numbers (toy).** Take a token $(1,2,3,6)$. LayerNorm gives $(-1.069,-0.535,0,1.604)$. With shift $0.5$ in every channel and scale $(1,0,-0.5,0)$ the modulation gives $(-1.069\cdot2+0.5,\ -0.535+0.5,\ 0\cdot0.5+0.5,\ 1.604+0.5)=(-1.638,\ -0.035,\ 0.5,\ 2.104)$. Suppose the attention output of this token is $(3,-2,1,0)$ and $\alpha_1=(0.5,1,0,0)$: the branch adds $(1.5,-2,0,0)$ to $x$. Channels with gate $0$ are untouched. In plain words: scale and shift reshape the input of a branch; the gate controls how much of the branch output survives.

**In numbers (real scale).** For DiT-XL, $d=1152$, so the conditioning layer has $1152\cdot6912=7.96$ million weights per block, one third of that block's 23.9 million parameters (our count: attention $4d^2$, MLP $8d^2$, modulation $6d^2$, so $18d^2$ plus biases). Over 28 blocks that is $669$ million parameters, and with embeddings and the final layer about $675$ million for the whole model. The paper's Table 1 [1] does not list parameter counts; this is our arithmetic. Our counts for the four sizes are about $33$, $130$, $458$ and $675$ million parameters for S, B, L and XL.

### Model sizes (paper's Table 1)

| Model | Layers $N$ | Hidden size $d$ | Heads | Gflops ($I=32$, $p=4$) |
|---|---|---|---|---|
| DiT-S | 12 | 384 | 6 | 1.4 |
| DiT-B | 12 | 768 | 12 | 5.6 |
| DiT-L | 24 | 1024 | 16 | 19.7 |
| DiT-XL | 28 | 1152 | 16 | 29.1 |

The configs run from about 0.4 (DiT-S/8, 0.36) to 118.6 Gflops over the twelve models [1] (four sizes times three patch sizes). A model is named by size and patch, so DiT-XL/2 is the XL config with $p=2$.

### The final layer and the output

$$\text{token}\in\mathbb R^d\ \xrightarrow{\ \text{adaptive LN, linear}\ }\ \mathbb R^{p\cdot p\cdot2C}\ \xrightarrow{\ \text{rearrange}\ }\ (I,I,2C) .$$

**Reading it like a sentence:**

- Each token is responsible for its own $p\times p$ patch and predicts $2C$ numbers per cell: $C$ for the noise and $C$ for the diagonal covariance.
- Rearranging is the exact inverse of patchify, so the output has the same spatial size as the input latent (plus the doubled channels).
- Drop the covariance half and the network could still denoise, but could not learn its variance.

**In numbers.** $p=2$, $C=4$: each token yields $2\cdot2\cdot8=32$ numbers; $256$ tokens give $8192=32\cdot32\cdot8$ numbers, exactly a $32\times32$ map with 8 channels. The script confirms that the patchify/unpatchify round trip on a toy latent returns the identical array.

## Derive it step by step

### Derivation 1: why an adaLN-Zero block starts as the identity, and why it still learns

Setting: the conditioning MLP is $m=W_m\,\mathrm{SiLU}(c)+b_m$ with $W_m=0$ and $b_m=0$ (zero-initialised).

1. Then $m=0$ for every $c$, so all six vectors are zero: $\beta_1=\gamma_1=\alpha_1=\beta_2=\gamma_2=\alpha_2=0$.
2. The first residual update is $x_{\text{mid}}=x+\alpha_1\odot A$ where $A=\mathrm{Attn}(\dots)$ is whatever the attention branch produced. With $\alpha_1=0$ the second term vanishes for any value of $A$: $x_{\text{mid}}=x$.
3. The same argument for the MLP branch gives $x'=x_{\text{mid}}+0=x$. The whole block is the identity map; stacking $N$ blocks is still the identity. (Same idea as zero-initialising the last batch-norm scale in each ResNet block, which the paper cites [1, 8].)
4. Does that kill learning? Check the gradient of a loss $\mathcal L$ with respect to each piece. Let $g=\partial\mathcal L/\partial x'$. Because $x'=x_{\text{mid}}+\alpha_2\odot M$ with $M$ the MLP branch, $\partial\mathcal L/\partial\alpha_2=g\odot M$ (summed over tokens). That is generally nonzero, because $M$ is whatever the (randomly initialised) MLP outputs.
5. The gradient to the MLP's own weights flows through $\alpha_2\odot M$, so it is $\alpha_2\odot g$ times local derivatives, which is exactly zero at step 0 because $\alpha_2=0$. Likewise for attention weights and for $\gamma,\beta$ (they only act inside the branch).
6. The modulation layer weights get $\partial\mathcal L/\partial W_m=(\partial\mathcal L/\partial m)\,\mathrm{SiLU}(c)^\top$, nonzero for the gate rows as soon as $\mathrm{SiLU}(c)\ne0$.
7. After the first optimiser step the gates are small but nonzero: $\alpha\approx-\eta\,(\partial\mathcal L/\partial\alpha)$. Now $\alpha\ne0$, so the branch weights get gradients $\alpha\odot g\ne0$, and learning proceeds in all parts. The identity start therefore loosens in a controlled way: first gates, then everything else.

**In numbers.** The script builds a toy block ($d=8$, 2 heads, 5 tokens) with random attention and MLP weights and a zero-initialised modulation layer. The largest difference between block output and input is $0.0$ exactly; with a randomly initialised modulation layer (plain adaLN style) it is $0.334$. A stack of 28 zero-initialised blocks also returns the input exactly. With a squared-error loss at initialisation the finite-difference gradient with respect to a gate weight is $-0.0168$ (nonzero), while the gradients with respect to the shift weight, to the attention output projection $W_o$ and to the MLP output projection $W_2$ are all exactly $0.0000$, as steps 4 to 6 predict. After 200 gradient steps applied only to the gate weights, the block moved away from the identity (maximum change $1.54$) and the loss dropped from $47.59$ to $36.90$. In plain words: the gates are the first thing to switch on, and everything downstream follows.

### Derivation 2: why Gflops, not parameters, track quality here

1. Parameters of a block come from matrices: $\approx 18d^2$ (derivation above), independent of the number of tokens $T$.
2. Compute per image is $\approx 12Td^2+2T^2d$ per block, which grows with $T$.
3. Change patch size from $p$ to $p/2$: $T\to4T$. The only changed matrices are the patch embedding ($p^2C\cdot d$ weights) and the final layer ($d\cdot p^2\cdot2C$ weights), and they get smaller or larger by a few hundred thousand numbers, a fraction of a percent of 675 million. So parameters stay almost fixed (the paper notes they even "slightly decrease" [1]) while compute grows about 4x.
4. The paper's experiment: models with the same parameters but different $T$ have very different FID, and models with different parameters but similar Gflops (their examples: DiT-S/2 and DiT-B/4) reach similar FID. So compute, not size, is the better predictor.

**In numbers.** The script counts $675.66$ M, $675.00$ M and $674.83$ M parameters for XL with $p=8,4,2$: a spread of under 1 M (0.1%) while Gflops go from $7.4$ (XL/8, our count) through $29.1$ (XL/4) to $118.6$ (XL/2), a $16\times$ range. In plain words: you buy quality with tokens as well as with width.

### Try to reconstruct it yourself

Without scrolling up: (a) a $64\times64\times4$ latent and patch size 4, how many tokens, and how many numbers per token before embedding? (b) A DiT-L block ($d=1024$): how many weights in its modulation layer, and what fraction of the block's roughly $18d^2$ weights is that? (c) If the gates are all exactly zero, what is $x'$ in terms of $x$?

<details><summary>Show the answer</summary>

(a) $T=(64/4)^2=256$ tokens, each with $4\cdot4\cdot4=64$ numbers. (b) The modulation layer maps $d\to6d$, so $1024\cdot6144\approx6.29$ million weights; the block has about $18\cdot1024^2=18.9$ million, so one third. (c) $x'=x$: both residual branches are multiplied by zero.

</details>

## A tiny worked example by hand

A latent of $4\times4$ cells and one channel ($C=1$), patch size $p=2$:

$$z=\begin{pmatrix}1&2&5&6\\3&4&7&8\\9&10&13&14\\11&12&15&16\end{pmatrix}.$$

1. **Tokens.** $T=(4/2)^2=4$. Reading patches row by row: token 1 is the top-left square $(1,2,3,4)$, token 2 is $(5,6,7,8)$, token 3 is $(9,10,11,12)$, token 4 is $(13,14,15,16)$. Each token has $p\cdot p\cdot C=4$ numbers. (The numbers were arranged so that each patch is a counting block.)
2. **Embed.** A shared linear layer maps each 4-number token to width $d$; say $d=2$ with weights $W=\begin{pmatrix}1&0\\0&1\\1&0\\0&1\end{pmatrix}$ (adds columns 1 and 3 into feature 1, columns 2 and 4 into feature 2). Token 1 becomes $(1+3,\ 2+4)=(4,6)$, token 2 becomes $(12,14)$, token 3 $(20,22)$, token 4 $(28,30)$.
3. **Condition.** Suppose $c$ yields shift $\beta=(0.5,-0.5)$, scale $\gamma=(1,0)$ and gate $\alpha=(0,0)$ at initialisation. Layer norm of token 1 $(4,6)$: mean $5$, deviation $\pm1$, so $(-1,1)$. Modulation: $(-1\cdot2+0.5,\ 1\cdot1-0.5)=(-1.5,\ 0.5)$.
4. **Block output.** Whatever attention does with these numbers, the gated result is multiplied by $\alpha=(0,0)$, so the token stays $(4,6)$. After a few thousand steps the gates may be, say, $(0.3,0.1)$ and an attention output of $(2,-1)$ would add $(0.6,-0.1)$.
5. **Decode.** A final linear layer (zero at initialisation in the paper) maps each token to $p\cdot p\cdot2C=8$ numbers. Rearranged, the 4 tokens give a $4\times4\times2$ map: a noise estimate and a variance estimate for every cell. At initialisation the whole output is exactly 0, so the noise prediction is 0 everywhere and the noise loss equals the squared norm of the true noise; training starts from there.

The script `ch66_dit.py` reproduces the patchify and unpatchify mechanics on an $8\times8\times4$ latent and prints that the round trip is exact.

## What actually changed vs. before

| | U-Net diffusion (ADM, LDM) | Diffusion Transformer |
|---|---|---|
| Backbone | convolutional ResNet blocks, attention at low resolution | plain ViT-style transformer on latent patches |
| Conditioning | adaptive norm in ResNet blocks | adaLN-Zero (also tested: in-context, cross-attention) |
| Complexity metric used | parameters, Gflops | Gflops, shown to predict FID |
| Compute at 256 x 256 (paper) | ADM 1120 Gflops, ADM-U 742, LDM-4 103.6 | DiT-XL/2 118.6 |
| Compute at 512 x 512 (paper) | ADM 1983, ADM-U 2813 | DiT-XL/2 524.6 |
| ImageNet 256 FID (paper, guided) | best prior diffusion: LDM-4-G 3.60 | DiT-XL/2-G 2.27 (scale 1.5), after 7M steps |
| ImageNet 512 FID (paper, guided) | best prior: ADM-G + ADM-U 3.85 | DiT-XL/2-G 3.04 |

Other facts from the paper [1]: unguided DiT-XL/2 reaches FID 9.62 (256 x 256); with only 2.35M steps (about the budget of ADM) XL/2 still reaches FID 2.55. At 256 x 256 the paper's Table 2 puts StyleGAN-XL at 2.30, so DiT-XL/2-G at 2.27 is just below it; at 512 x 512 the same kind of table lists StyleGAN-XL at 2.41, lower than DiT's 3.04, so the 512 x 512 claim is about diffusion models only.

Training recipe (paper [1]): AdamW, constant learning rate $10^{-4}$, no weight decay, batch size 256, horizontal flips only, EMA of weights with decay 0.9999, no learning-rate warmup and no regularisation needed, and "we did not observe any loss spikes". XL/2 trains at roughly 5.7 iterations per second on a TPU v3-256 pod: 7M steps is $7\times10^6/5.7/86400=14.2$ days (our arithmetic).

**The scaling claim as the paper states it [1].** "DiTs with higher Gflops, through increased transformer depth/width or increased number of input tokens, consistently have lower FID", and "there is a strong correlation between the network complexity (measured by Gflops) vs. sample quality (measured by FID)". They also test whether spending more at sampling time can replace a bigger model: "scaling-up sampling compute does not compensate for a lack of model compute". Their example: DiT-L/2 with 1000 steps uses $80.7$ Tflops per image, while DiT-XL/2 with 128 steps uses $15.2$ Tflops ($118.6\cdot128/1000=15.2$, $5.3\times$ less), yet XL/2 has the better FID-10K (23.7 versus 25.9).

## Run it yourself

```
python3 book/code/ch66_dit.py
```

The script (numpy only, about 10 seconds) does seven things:

1. Patchify and unpatchify on an $8\times8\times4$ toy latent and prints that the round trip is exact; shows the token counts for $p=2,4,8$ and for 512 x 512.
2. Counts multiply-adds of every DiT size and compares with the paper's Gflops (agreement within about 1%, 118.62 against 118.6 for XL/2).
3. Counts the parameters of DiT-XL/2 from the architecture description.
4. Computes the timestep embedding and the adaLN modulation on a toy token.
5. Builds a small numpy DiT block with adaLN-Zero, checks it is the identity at initialisation (difference exactly 0), shows the gradient structure at initialisation, and trains the gates for 200 steps.
6. Shows the final-layer shapes ($32$ numbers per token, a $32\times32\times8$ map).
7. Prints the noise schedule values, a guidance example and the sampling-compute comparison.

## Why it matters / what to remember

- A **plain transformer** on latent patches replaces the U-Net in diffusion models, with no special inductive bias beyond patching and position codes, and it beats the previous best diffusion models on class-conditional ImageNet in the paper's tests.
- **Tokens are a compute dial.** The number of tokens is $(I/p)^2$; halving the patch size quadruples compute while the parameter count barely moves.
- **Gflops predict quality.** The paper's central empirical claim: more forward-pass compute, via depth, width or tokens, means better FID, so you can plan like in language-model scaling.
- **adaLN-Zero** injects the noise level and class through per-channel scale, shift and a gate that starts at zero, so every block begins as the identity. It was the cheapest and the best of the four variants tried.
- The backbone is **separable from the training target**: DiT uses noise prediction in the paper, but the same transformer can be trained to predict a velocity (Chapter 58) without architectural change. The widespread use of DiT-style transformers in later image and video generators is outside this paper; we did not verify those systems' details here.

## Common misunderstandings

- "DiT works on pixels." No. The transformer sees VAE latents of size $32\times32\times4$ (for 256 x 256 images). The paper says the idea could be applied to pixel space unchanged, but that is not what they test.
- "More parameters means better images." In this paper the better predictor is Gflops. Models with nearly equal parameters and different patch sizes behave very differently.
- "adaLN-Zero zero-initialises the whole network." Only the modulation layer (in the released code including its bias) and the final output layer start at zero; attention and MLP weights are initialised normally. The network is the identity at the start because of the gates, not because everything is zero.
- "The conditioning is different for every image patch." No; adaLN uses one conditioning vector per image, applied identically to all tokens. Cross-attention would be the way to give different tokens different content, at about 15% more compute.
- "A bigger model can be replaced by more sampling steps." The paper tests exactly this and says more sampling compute does not make up for a smaller model.
- "FID 2.27 is the result of the architecture alone." That number is with classifier-free guidance scale 1.5 on three latent channels after 7 million training steps; without guidance it is 9.62.

## Check your understanding

**1. Token counting.** A $128\times128$ latent with 4 channels is patchified with $p=4$. How many tokens, and how many numbers per token before embedding? How does the token count change if $p$ is halved?

<details><summary>Show solution</summary>

$T=(128/4)^2=1024$ tokens, each with $4\cdot4\cdot4=64$ numbers. Halving $p$ to 2 gives $(128/2)^2=4096$ tokens, four times as many.

</details>

**2. Why identity at initialisation?** In an adaLN-Zero block the gates are all exactly 0. State $x'$ in terms of $x$, and explain why the gradient to the gate weights is nevertheless nonzero.

<details><summary>Show solution</summary>

$x'=x+0\odot A+0\odot M=x$. The gradient of the loss with respect to a gate is $g\odot(\text{branch output})$, where $g$ is the gradient arriving at the block output; the branch output is generally nonzero, so the gate weights learn. The weights inside the branch get gradient proportional to the gate, which is 0 at step 0, so they only start learning after the gates have moved.

</details>

**3. Parameters of the modulation layer.** DiT-B has $d=768$ and 12 blocks. How many weights (ignoring biases) in all the modulation layers? Compare with the whole model's roughly 130 million parameters (our count).

<details><summary>Show solution</summary>

Per block $768\cdot6\cdot768=3{,}538{,}944$; times 12 is $42{,}467{,}328$, about $42.5$ M. That is $42.5/130\approx33\%$ of the model, which matches the "one third of the block" ratio.

</details>

**4. Gflops scaling.** DiT-XL/4 costs 29.1 Gflops. Using that quadrupling the tokens roughly quadruples the cost, estimate DiT-XL/2 and compare with the paper's 118.6. Why is the ratio a little above 4?

<details><summary>Show solution</summary>

$4\times29.1=116.4$; the paper reports $118.6$, a ratio of $4.08$. The extra comes from the attention scores, whose cost grows with $T^2$ rather than $T$: relative to the projection and MLP cost they add $T/(6d)$, which is $0.93\%$ at $T=64$ and $3.7\%$ at $T=256$ for $d=1152$.

</details>

**5. Guidance.** The unconditional prediction at one position is $0.1$ and the conditional prediction is $0.5$. What is the guided prediction at $s=1$ and $s=2$? What does the paper say happens to diversity as $s$ grows?

<details><summary>Show solution</summary>

$s=1$: $0.5$ (standard conditional sampling). $s=2$: $0.1+2\cdot0.4=0.9$. The paper (Appendix B) observes that larger scales increase visual fidelity and decrease sample diversity.

</details>

**6. Sampling versus model compute.** DiT-XL/2 uses 118.6 Gflops per pass. How many Tflops does a 128-step sample cost, and how does this compare with a smaller model, DiT-L/2, that the paper runs for 1000 steps at 80.7 Tflops?

<details><summary>Show solution</summary>

$118.6\cdot128=15{,}180.8$ Gflops $=15.2$ Tflops. DiT-L/2 with 1000 steps uses $80.7/15.2=5.3$ times more compute, and the paper still finds XL/2 better (FID-10K 23.7 versus 25.9).

</details>

## Source papers

- arXiv 2212.09748, "Scalable Diffusion Models with Transformers", William Peebles (UC Berkeley) and Saining Xie (New York University); the work was done during an internship at Meta AI (FAIR). First submitted 19 Dec 2022; text read here is version v2 (2 Mar 2023). Equations and tables quoted from Sections 3.1, 3.2, 4, 5 and Appendix A.
- For the exact block code (the $(1+\text{scale})$ modulation, the six-way split and the zero initialisation of the modulation layers and final layer) we read the authors' released `models.py` in the facebookresearch/DiT repository; that detail is from the code, not from the paper text.

Reading order: abstract and Figure 3 (the architecture), then Section 3.2 (patchify and the four block types), then Figures 5 and 8 (block comparison and Gflops against FID), and only then the results tables.

## What's next

Chapter 58 (flow matching) shows how to train the same transformer with a straight-line velocity target and fewer sampling steps. For the attention layers inside the block, Chapter 54 (FlashAttention) explains why 1024-token attention is cheap to run, and Chapter 67 asks whether attention itself can be replaced by a fixed-size recurrent state.

## References

[1] Peebles, W., Xie, S. (2022). Scalable Diffusion Models with Transformers. arXiv preprint arXiv:2212.09748 (read: v2, 2 March 2023). <https://arxiv.org/abs/2212.09748>

[2] Ho, J., Jain, A., Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://arxiv.org/abs/2006.11239>

[3] Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022)*. <https://arxiv.org/abs/2112.10752>

[4] Dhariwal, P., Nichol, A. (2021). Diffusion Models Beat GANs on Image Synthesis. *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*. <https://arxiv.org/abs/2105.05233>

[5] Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *International Conference on Learning Representations (ICLR 2021)*. <https://arxiv.org/abs/2010.11929>

[6] Nichol, A., Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. *Proceedings of the 38th International Conference on Machine Learning (ICML 2021)*. <https://arxiv.org/abs/2102.09672>

[7] Ho, J., Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv preprint arXiv:2207.12598. <https://arxiv.org/abs/2207.12598>

[8] Goyal, P., Dollar, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., Tulloch, A., Jia, Y., He, K. (2017). Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. arXiv preprint arXiv:1706.02677. <https://arxiv.org/abs/1706.02677>
