**Keep V2 live.** V2.4 correctly answered 26 of 412 supported uploads, made two mistakes and sent 384 for review. It rejected all 25 unsupported mosaic cases. Across the whole collection that means 28 diagnoses and 409 deferrals. The 92.9% accuracy among issued answers is based on only 28 decisions.

**The main constraint is the out-of-distribution (OOD) gate.** It stopped 351 supported images before the confidence and agreement checks. Compared with the same pair running without this gate, it blocked 95 correct calls, 28 errors and 11 incorrect mosaic diagnoses. Removing the gate outright would bring back those errors.

**Compared with V2.3**, V2.4 deferred 45 of the previous 46 mistakes and repeated one. It also deferred 85 of the previous 103 correct answers. It answered eight previously deferred cases correctly and one incorrectly. On PlantDoc it answered just six of 267 photos.

**The two new diseases show the gap between recognition and delivery.** Each CNN recognized 59 of 60 Alternaria photos, yet only 11 reached the user as correct diagnoses. ConvNeXt recognized eight of ten mildew photos and EfficientNet recognized nine. Only three passed all checks. Healthy, rust and scab together received nine correct answers from 332 photos, including only one correct scab diagnosis.

**Next experiment.** Reconcile the black rot and frogeye labels, then use a new field calibration set with verified healthy leaves, rust, scab and unsupported diseases from different orchards. Compare policies at the same coverage and the same mosaic rejection target. Keep this replay out of fitting and reserve another collection for final testing.
