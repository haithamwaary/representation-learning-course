# Per-class k-NN accuracy on Tiny-ImageNet test (50 images per class, so one class has a standard error of about 3-7 points)

**Contractive AE**: mean 6.04%, 59 of 200 classes at 0%.  
Best: jellyfish (50%), freight car (44%), dugong (42%), orange (42%), viaduct (32%), seashore (30%), flagpole (28%), lifeboat (24%), black widow (22%), spider web (20%).  

**Vanilla AE**: mean 6.37%, 52 of 200 classes at 0%.  
Best: jellyfish (52%), dugong (46%), freight car (44%), orange (40%), seashore (30%), viaduct (28%), black widow (28%), flagpole (26%), obelisk (26%), lemon (24%).  

**Random frozen**: mean 4.50%, 82 of 200 classes at 0%.  
Best: dugong (64%), jellyfish (62%), orange (44%), freight car (36%), obelisk (30%), seashore (28%), goldfish (24%), candle (22%), lemon (22%), viaduct (20%).  

Classes at 0% for all three encoders: 37 of 200. Examples: European fire salamander, bullfrog, tailed frog, boa constrictor, koala, American lobster, Yorkshire terrier, standard poodle, monarch, guinea pig, bighorn, abacus, basketball, binoculars, birdhouse.  
Largest CAE minus vanilla gaps (in points; compare with the per-class noise above): bullet train -10, stopwatch +8, obelisk -8, American alligator +6, albatross -6, sulphur butterfly -6, pizza +6, black widow -6.