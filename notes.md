Try approaches
 - v-pred cosine
 - flow matching
 - try rectification (too expensive!)


cifar-10
- fix normalization
- better training schedule!
- need batchnorms probably
- concat embeddings instead of adding both?
  wait, thats actually the same thing
nn.Dropout2d(0.1, inplace=True),

rng = torch.quasirandom.SobolEngine(1, scramble=True)


in cfg, put cond and uncond as batch instead of doing two fwd passes

final train loss
u-net 1: 0.27292
DiT_B_4: 0.26648

check validation loss?
 - make large batch of validation set + w fixed timesteps and check loss

should also check FID probably

try EMA

## audio model

base synthesis based on input quadrature pair to generate pitched sounds

conditioning based on some input features like spectral centroid etc

RAVE
https://github.com/acids-ircam/RAVE
pretrained models: https://acids-ircam.github.io/rave_models_download
