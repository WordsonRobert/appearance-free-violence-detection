# Error-taxonomy codebook (fixed before rating; A-004 Q12)

Rate each clip independently. Pick exactly ONE primary code (`category`), the one that best explains why a
geometry-only (boxes/keypoints/tracks) violence detector could get this clip wrong or right; free text in `notes`.
You do not see the label, the model's prediction or its score. Do not discuss clips with the other rater.

| code | name | definition |
|---|---|---|
| OCC | occlusion / crowd | people overlap heavily or a crowd hides the interaction |
| DARK | low light / poor image | night, low contrast, heavy blur or compression that makes people hard to see |
| CONTACT | non-violent contact | close body contact that is not violence (sport, hugging, dancing, play-fighting) |
| SMALL | small persons / far camera | people occupy a small part of the frame |
| CAMMOV | camera motion | strong camera shake, panning or zoom |
| DETFAIL | person detection failure | people clearly present but likely missed (unusual pose, truncation, edge of frame) |
| BRIEF | brief / ambiguous action | the violent action is very short, partial, or happens off-frame |
| ANNOT | annotation doubt | the clip's violent / non-violent label itself looks questionable |
| CLEAR | clear case | nothing unusual; the clip is easy to judge |
| OTHER | other | none of the above (describe in notes) |
