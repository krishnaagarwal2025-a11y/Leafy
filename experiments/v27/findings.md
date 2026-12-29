**Keep V2 live.** V2.7 correctly diagnosed 67 of 412 supported uploads, eight more than V2.6 but 23 fewer than V2. Among the 71 diagnoses issued, 67 were correct (94.4%). This excludes 341 deferrals. Live V2 figures come from the saved replay, not new web requests.

## What changed

- Both CNNs improved by about 4.6 percentage points in forced classification accuracy. ConvNeXt-Tiny recognized 14 more healthy leaves. EfficientNet-B3 recognized ten more healthy leaves and ten more rust cases.
- V2.7 answered 16 cases previously deferred by V2.6, getting 13 right. It deferred five prior correct calls and five prior errors. The remaining prior error persisted. None of the six prior errors became a correct diagnosis.
- Scab accounted for all four supported mistakes. Three were labeled rust and one Alternaria. Only five of 97 scab cases were correctly diagnosed. Both unsupported mosaic mistakes also received Alternaria labels.
- Removing disagreement review would leave 65 correct and three wrong. The review added two correct diagnoses and one error. Low confidence and the OOD gate together account for 270 of 341 supported deferrals.
- On the earlier 228 field validation images, macro-F1 fell from 0.880 to 0.870 for ConvNeXt-Tiny and from 0.913 to 0.911 for EfficientNet-B3. The replay gains vary by dataset. Prioritize field scab examples, validation-only recalibration and comparison at equal coverage before promotion.

## Verification and method
