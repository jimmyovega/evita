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

## Observed UI: Portrait Retouching panel (2026-12-06)
Recorded by looking at the running app on a licensed install. Only the visible labels and how they are grouped were written down. No sliders were moved, and no screenshots were kept.
This is the list of controls a user sees. Tags show where each group lands on our roadmap. **(L/R)** marks a pair of left/right sliders with a link toggle. **toggle** is an on/off switch.

**Panel frame**
- Subject profile chips: Female · Male · Child · Elderly Female · Elderly Male · Indiv. · All. Settings apply per detected person type, so one preset can treat a group photo's members differently.
- A **Master Slider** (0–100) scales every effect in the panel.
- Each section has show/hide (eye), reset, and a brush icon for painting the effect in or out.
- Footer: **Save Preset** · **Sync** (copy settings to other photos).

**Blemish Removal** (M4)
- Face Refinement:
  - Freckles & Acne
  - Face Mole Removal (toggle)
  - Reduce Face Shine
  - Dark Circles
  - Eye Bags (+ Lower Eyelids)
  - Remove Glasses Glare
  - Nostril Cleanup
  - Lip Wrinkles & Flakes
  - Double Chin (+ Intensity, Shadow)
  - Beard Protection (toggle)
- Facial Wrinkles:
  - Forehead
  - Eleven Lines
  - Eye
  - Nasal
  - Smile Line (L/R)
  - Cheek
  - Marionette
  - Perioral
- Body Refinement:
  - Body Blemishes
  - Neck Wrinkles
  - Armpit Touch-up
  - Stomach Stretch Marks
  - Stretch Marks
  - Tattoos (Beta toggle)

**Skin Retouching** (M4)
- Facial Skin: Even (Dodge & Burn) · Sculpt (Dodge & Burn) · Textured Smoothing · Frequency Separation · Skin Softening.
- Body Skin: Even (Dodge & Burn) · Frequency Separation · Skin Softening.
- Skin Texture: presets None / Matte / Satin / Dewy, plus Glossiness, Texture and Clarity.
- Skin Tone:
  - AI Unify Face Complexion
  - AI Unify Body Complexion
  - Unify Body Complexion
  - AI Body Complexion (eyedropper)
  - Select Skin Tone (swatches)
  - Temperature
  - Tint
  - Skin Radiance
  - Rosy Complexion
  - Remove Tan Lines (toggle)

**Facial Reshape** (M5). Head Pose Up/Down sits above six sub-tabs, and each sub-tab ends with a Symmetrize toggle.
- Face Shape:
  - Face (L/R), Temple (L/R), Cheekbones (L/R), Jaw (L/R)
  - Face Size
  - V-Shape (L/R)
  - Jaw Length
  - Face Width (L/R)
  - Chin Taper, Chin Length
  - Chin Shape (L/R)
- Face Ratio: Hairline · Forehead Height (L/R) · Forehead Width (L/R) · Philtrum · Middle Section · Lower Section.
- Eyebrows: Thickness · Distance · Tilt · Arch Height · Position (all L/R).
- Eyes: Full Eye Size · Eyeball Size · Height · Width · Distance · Inner Corner · Outer Corner · Tilt · Position (all L/R; size defaults to 100).
- Nose: Size · Length · Horizontal · Nose Bridge · Width · Nose Tip.
- Mouth: Size · Width · Vertical · Horizontal · Tilt · M-shaped Lips · Upper Lip · Lower Lip.

**Facial Expression** (M5)
- Gummy Smile (L/R) · Gentle Smile.
- Smile Generation presets: None / Toothy / Neutral (Beta). This is generative, so it would need a generative model.

**Teeth** (M6)
- Teeth Whitening (with a submenu)
- Teeth Alignment (stepped slider)
- Pretty Teeth (toggle)
- These are disabled when no teeth are visible.

**Eyes** (M6)
- Brightness (L/R, with a submenu) · Remove Glasses Glare · Eye White Enhance (submenu) · Red Eye Removal (toggle).
- Eye Symmetry (toggle), with Eye Level, Eye Balance, and a reference-eye choice ("Auto Detect" or a fixed eye).
- Iris Correction: AI Iris Correction (toggle).
- Catchlights: General / Indoors tabs, with presets None and 01–06.

**Makeup** (M6)
- Sliders: Highlights · Contour Intensity · Eyebrow Makeup (L/R) · Eye Makeup amount (L/R) · Lip Makeup amount.
- Categories:
  - Makeup Suite
  - Eyebrows
  - Eyeshadow
  - Eyelashes
  - Eyeliner
  - Contacts
  - Blush
  - Lipstick
  - Contour
  - Face Decorations
- About 25 named suites (Nude, Chic, Sweet, Youthful, Vintage, Hardcore, Grace, Cat Eyes, Freckles, Sheer, Caramel, Elegant, Vivid, Chiseled, Innocent, Newborn, …).

**Hair** (M6)
- Hair Reshape: Hair Part Line · Top Hair Volume · Side Hair Volume (L/R) · Hairline.
- Hair Perfection: Stray Hairs Removal (submenu) · Smooth Hair (submenu) · Hair Shine Enhancement.
- Hair Color Adjustments: White Hair Blackening (Beta).
- Hair Color presets: None and H01–H13.

**Hands** (M6)
- Even (Dodge & Burn) · Hand Vein · Hand Reshape.
- Links to the AI Lab Nail Touch-Up.

**Full Body Reshape** (M5)
- Full Body: AI Reshape (submenu) · Head · Body · Height.
- Upper Body:
  - Upper Body Length
  - Neck Width (L/R)
  - Neck Length
  - Shoulder Width (L/R)
  - Arms
  - Breasts
  - Waist Width (L/R)
  - Waist Length
  - Hips
- Leg: Leg Width (Thigh, Calf) · Leg Length (submenu).
- Links to the AI Lab Liquify Background Repair.

**Feet** (M6)
- Foot Veins.

**AI Lab.** These are separate one-shot tools. They were not opened, because opening one could start processing on the photo.
- Belly Slimming
- Strong Glare Removal
- Face Shadow Removal
- Golden Blonde Hair
- Nail Touch-Up
- Liquify Background Repair

### Takeaways for Evita
- **Workflow features:**
  - per-person-type settings
  - a master strength slider
  - a per-section brush to paint effects in or out
  - presets and sync
  These belong in the editor shell (M2/M8), not in individual effects.
- **Paired L/R sliders** are everywhere in reshaping. Our parameter schema needs a first-class "paired, linkable" slider type.
- **Gaps against our roadmap:**
  - Face Ratio proportions
  - Eyebrow reshape
  - Hair reshape (volume, part line, hairline)
  - Hand and foot veins
  - Catchlight presets
  - Smile generation and Teeth Alignment
  - Makeup categories (Contacts, Face Decorations)
  - Skin texture presets (Matte/Satin/Dewy)
  - Shoulder width
  - Leg length
  Smile generation, alignment and the AI Lab tools need generative models, so they are stretch goals.
