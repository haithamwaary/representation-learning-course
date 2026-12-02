Test accuracy on Tiny-ImageNet, top-1 / top-5 (%). Standard error about 0.2 points near 5%, 0.5 near 40%.

|                      | k-NN         | linear probe   | fine-tune 1%   | fine-tune 10%   | fine-tune 100%   |
|:---------------------|:-------------|:---------------|:---------------|:----------------|:-----------------|
| Contractive AE       | 6.04 / 15.23 | 7.64 / 20.71   | 3.52 / 11.34   | 11.27 / 29.38   | 26.23 / 51.41    |
| Vanilla AE           | 6.37 / 15.60 | 7.45 / 20.15   | 3.82 / 11.96   | 11.90 / 29.24   | 26.31 / 51.49    |
| Random frozen        | 4.50 / 13.54 | 8.17 / 22.13   | -              | -               | -                |
| Supervised (scratch) | -            | -              | 3.62 / 11.85   | 12.12 / 30.30   | 28.51 / 53.52    |