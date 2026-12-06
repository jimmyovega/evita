# Evoto feature taxonomy (research notes)

Source: static, read-only inspection of a locally installed, licensed Evoto (`C:\Program Files\Evoto`) with REA, 2026-12-06.
Only names and architecture facts are recorded. **No code, models, shaders, configs, or assets were extracted or decrypted, and none may be used.**

## Architecture observations
- Native C++, Qt5 (Widgets/QML/WebEngine). Heavy work in a separate `Evoto-worker.exe` process.
- Inference markers: ONNX Runtime (DirectML, CUDA, TensorRT, OpenVINO EPs), MNN, TNN, OpenCV, dlib. (String markers — presence, not proof of use.)
- Rendering via GLSL on ANGLE (EGL/GLES → D3D11).
- Models shipped in one obfuscated 1.85 GB archive; per-effect configs obfuscated too.
- Effects are modular: one config folder per effect, analysis shared across effects.

## Effect modules (≈110) grouped for our roadmap
- **Skin (M4):** FaceDermabrasionHLF, BodyDermabrasionHLF, FacePortraiture, BodyPortraiture, FaceAcne(+Baby, NoFace), BodyAcne, Wrinkle(V1), RemoveEyeBag, NeckLines, GrowthLine, StretchMark, Degreasing, AIShine, AISkinUnify, BodySkinUnify, MultiplePeopleAISkinUnify, SkinUnifyColorPicker, SkinAdjust, SkinLighten, SkinTexture, DeTattoo, RemoveTanLines, RemoveBlueVeins, FootRemoveBlueVeins, NoseFlaw, LipWrinkleRepair, CollarBoneEnhance, NeutralGray*(dodge & burn)
- **Reshape (M5):** Liquify, AIReshape, AILiquifyRepairPostProcess, PoseRefine, SubPoseRefine, FaceShaping3D, FaceSurgery, FaceStereo, FacePlump, EyesSize, DoubleChin, SmileMouth(3D), CloseMouth, PursedLipsSmile, RepairBreast, PerspectiveTransform
- **Eyes/teeth/hair/makeup (M6):** BrightEye, EyeWhiten, EyeRemoveRedBlood, IrisEditing(+RedMask), RedEyeReduction, EyelidGenerator, RemoveDoubleEyelid, TeethWhitenV3, ToothBeauty, ToothRepairing, RemoveGingiva, HairSmooth, HairGloss, HairColorAdjust, HairColorUnify, HairSeam, RemoveWhiteHair, RemoveStubble, RemoveHair, BeardProtect, Makeups, MakeupEnhance, MakeupProtect
- **Clothes & background (M7):** ClothesCrease, ClothesBlemishRemoval, ClothesEdgeSmooth, ClothRemoveSweat, BgClean, BgBalance, BgEnhance, BgDeMoire, BgMistake, BgShadow(+Retain), BgFloorReflection, BgReplaceCustomColor, MatteRefinement(+Mix), Inpaint, GlassReflectionRemoval, LensBlur
- **Global/other (M8+):** Filters, LensCorrect, PostCropVignetting, RealGrain, CustomizeWaterMark, PetBrightEye, RemovePetHair, templates (BgReplace, FilterXMP, SkyReplace)
