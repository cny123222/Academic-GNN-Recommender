# Full experiment run

```
=== REPORT EXPERIMENT BATCH START ===

building held-out context (seed 0) ...
loading raw graph + held-out split ...
loading held-out score dumps ...
computing signal columns (select) ...
computing signal columns (test) ...
context ready: select=136584 test=136584 pairs

########## main_table ##########

=== 1. MAIN TABLE (held-out test Macro-F1) ===
M0 structural baseline       : mF1=0.8667(best 0.9190)  F1=0.8763  acc=0.8674  P=0.8211  R=0.9396  AUC=0.9579  PR-AUC=0.9683
M1 GNN base only             : mF1=0.9530(best 0.9534)  F1=0.9528  acc=0.9530  P=0.9572  R=0.9484  AUC=0.9899  PR-AUC=0.9907
M2 + SSL pool                : mF1=0.9546(best 0.9548)  F1=0.9544  acc=0.9546  P=0.9587  R=0.9501  AUC=0.9907  PR-AUC=0.9912
M3 linear anchor (+n2v MAX)  : mF1=0.9555(best 0.9556)  F1=0.9554  acc=0.9555  P=0.9586  R=0.9521  AUC=0.9912  PR-AUC=0.9917
M4 full meta-stack (blend)   : mF1=0.9568(best 0.9568)  F1=0.9567  acc=0.9568  P=0.9585  R=0.9549  AUC=0.9918  PR-AUC=0.9923
-- main_table done in 30.6s

########## A1_signal_ablation ##########

=== E1 ablation | fusion=blend blend_w=0.5 ===
FULL (all signals): best-thr Macro-F1=0.9568

leave-one-out (delta vs full; negative = signal helped):
  -base           Macro-F1=0.9562  delta=-0.0007
  -pool           Macro-F1=0.9558  delta=-0.0010
  -n2v_mean       Macro-F1=0.9569  delta=+0.0000
  -n2v_max        Macro-F1=0.9560  delta=-0.0008
  -content_mean   Macro-F1=0.9569  delta=+0.0001
  -content_max    Macro-F1=0.9568  delta=-0.0000
  -overlap        Macro-F1=0.9568  delta=-0.0001
  -coauthor       Macro-F1=0.9568  delta=+0.0000
  -cociteauthor   Macro-F1=0.9570  delta=+0.0001
  -nc             Macro-F1=0.9569  delta=+0.0001
  -is_cold        Macro-F1=0.9568  delta=+0.0000

cumulative add (greedy report order):
  +base           Macro-F1=0.9532
  +pool           Macro-F1=0.9548
  +n2v_mean       Macro-F1=0.9551
  +n2v_max        Macro-F1=0.9562
  +content_mean   Macro-F1=0.9562
  +content_max    Macro-F1=0.9562
  +overlap        Macro-F1=0.9567
  +coauthor       Macro-F1=0.9567
  +cociteauthor   Macro-F1=0.9569
  +nc             Macro-F1=0.9568
  +is_cold        Macro-F1=0.9568
-- A1_signal_ablation done in 27.1s

########## A2_fusion ##########

=== A2. fusion-mode ablation (all signals) ===
  linear   mF1=0.9555(best 0.9556)  F1=0.9554  acc=0.9555  P=0.9586  R=0.9521  AUC=0.9912  PR-AUC=0.9917
  gbdt     mF1=0.9567(best 0.9571)  F1=0.9565  acc=0.9567  P=0.9609  R=0.9521  AUC=0.9919  PR-AUC=0.9924
  blend    mF1=0.9568(best 0.9568)  F1=0.9567  acc=0.9568  P=0.9585  R=0.9549  AUC=0.9918  PR-AUC=0.9923
-- A2_fusion done in 2.6s

########## A3_ssl_members ##########

=== E4 self-supervised member contribution ===
  drop       mF1=0.9523(best 0.9524)  F1=0.9522  acc=0.9523  P=0.9544  R=0.9501  AUC=0.9899  PR-AUC=0.9904
  crossview  mF1=0.9516(best 0.9518)  F1=0.9514  acc=0.9516  P=0.9550  R=0.9479  AUC=0.9897  PR-AUC=0.9902
  meta       mF1=0.9515(best 0.9518)  F1=0.9513  acc=0.9515  P=0.9554  R=0.9472  AUC=0.9896  PR-AUC=0.9901
  ensemble   mF1=0.9524(best 0.9525)  F1=0.9523  acc=0.9524  P=0.9536  R=0.9511  AUC=0.9900  PR-AUC=0.9905
-- A3_ssl_members done in 0.5s

########## B1_connector_regime ##########

=== E2 connector-regime | fusion=blend blend_w=0.5 ===

  by overlap:
    0            n=85716   pos_rate=0.221  Macro-F1@global=0.9178
    1            n=15796   pos_rate=0.927  Macro-F1@global=0.7526
    2-3          n=16528   pos_rate=0.982  Macro-F1@global=0.6142
    4-7          n=12251   pos_rate=0.993  Macro-F1@global=0.5219
    8+           n=6293    pos_rate=0.999  Macro-F1@global=0.4998

  by coauthor:
    0            n=96989   pos_rate=0.298  Macro-F1@global=0.9297
    1            n=22131   pos_rate=0.992  Macro-F1@global=0.5240
    2-3          n=10356   pos_rate=0.997  Macro-F1@global=0.4992
    4-7          n=4200    pos_rate=0.999  Macro-F1@global=0.4998
    8+           n=2908    pos_rate=1.000  Macro-F1@global=0.4999

  by cociteauthor:
    0            n=53520   pos_rate=0.068  Macro-F1@global=0.8743
    1            n=12770   pos_rate=0.320  Macro-F1@global=0.9120
    2-3          n=12716   pos_rate=0.590  Macro-F1@global=0.9050
    4-7          n=13189   pos_rate=0.800  Macro-F1@global=0.8779
    8+           n=44389   pos_rate=0.958  Macro-F1@global=0.7935

  by nc:
    0            n=51701   pos_rate=0.040  Macro-F1@global=0.7797
    1            n=10962   pos_rate=0.210  Macro-F1@global=0.8642
    2-3          n=10801   pos_rate=0.510  Macro-F1@global=0.8888
    4-7          n=12667   pos_rate=0.785  Macro-F1@global=0.8725
    8+           n=50453   pos_rate=0.961  Macro-F1@global=0.7872
-- B1_connector_regime done in 1.3s

########## B2_cold_warm ##########

=== E3 cold/warm | fusion=blend blend_w=0.5 ===

  by author_ref_degree:
    0            n=0
    1-2          n=104     pos_rate=0.500  Macro-F1@global=0.8003
    3-5          n=240     pos_rate=0.500  Macro-F1@global=0.9373
    6-10         n=984     pos_rate=0.500  Macro-F1@global=0.9715
    11-25        n=8430    pos_rate=0.500  Macro-F1@global=0.9687
    26+          n=126826  pos_rate=0.500  Macro-F1@global=0.9561

  by total_connectivity:
    0            n=51701   pos_rate=0.040  Macro-F1@global=0.7797
    1            n=10962   pos_rate=0.210  Macro-F1@global=0.8642
    2-3          n=10801   pos_rate=0.510  Macro-F1@global=0.8888
    4-7          n=12667   pos_rate=0.785  Macro-F1@global=0.8725
    8+           n=50453   pos_rate=0.961  Macro-F1@global=0.7872
-- B2_cold_warm done in 1.3s

########## B3_gbdt_importance ##########

=== E6 GBDT permutation feature importance (on test) ===
  base           importance=+0.1408 +/- 0.0009
  n2v_max        importance=+0.0167 +/- 0.0003
  pool           importance=+0.0159 +/- 0.0004
  content_max    importance=+0.0032 +/- 0.0001
  n2v_mean       importance=+0.0002 +/- 0.0000
  overlap        importance=+0.0002 +/- 0.0000
  nc             importance=+0.0001 +/- 0.0000
  coauthor       importance=+0.0001 +/- 0.0000
  cociteauthor   importance=+0.0001 +/- 0.0000
  content_mean   importance=+0.0001 +/- 0.0000
  is_cold        importance=+0.0000 +/- 0.0000
-- B3_gbdt_importance done in 6.3s

########## S1_threshold ##########

=== E8 threshold sensitivity | fusion=blend blend_w=0.5 ===
  select-chosen thr=0.5019  test-optimal thr=0.5029
    thr=0.4029 (best-0.10) Macro-F1=0.8961
    thr=0.4529 (best-0.05) Macro-F1=0.9380
    thr=0.4829 (best-0.02) Macro-F1=0.9532
    thr=0.4929 (best-0.01) Macro-F1=0.9559
    thr=0.5029 (best+0.00) Macro-F1=0.9568
    thr=0.5129 (best+0.01) Macro-F1=0.9554
    thr=0.5229 (best+0.02) Macro-F1=0.9523
    thr=0.5529 (best+0.05) Macro-F1=0.9356
    thr=0.6029 (best+0.10) Macro-F1=0.8949
-- S1_threshold done in 1.3s

########## S2_blend_weight ##########

=== S2. blend-weight sensitivity (all signals) ===
  blend_w=0.0  best-thr Macro-F1=0.9556
  blend_w=0.3  best-thr Macro-F1=0.9565
  blend_w=0.5  best-thr Macro-F1=0.9568
  blend_w=0.55 best-thr Macro-F1=0.9570
  blend_w=0.6  best-thr Macro-F1=0.9572
  blend_w=0.65 best-thr Macro-F1=0.9572
  blend_w=0.7  best-thr Macro-F1=0.9573
  blend_w=1.0  best-thr Macro-F1=0.9571
-- S2_blend_weight done in 9.2s

########## S3_linear_weights ##########

=== S3. linear-anchor weight sensitivity ===
  base:n2v_max:pool=0.44:0.11:0.45  best-thr Macro-F1=0.9556
  base:n2v_max:pool=0.6:0.1:0.3  best-thr Macro-F1=0.9557
  base:n2v_max:pool=0.5:0.0:0.5  best-thr Macro-F1=0.9548
  base:n2v_max:pool=0.34:0.33:0.33  best-thr Macro-F1=0.9544
-- S3_linear_weights done in 0.5s

########## S4_gbdt_hparams ##########

=== S4. GBDT hyperparameter sensitivity (one-at-a-time) ===
  learning_rate=0.03   best-thr Macro-F1=0.9569
  learning_rate=0.05   best-thr Macro-F1=0.9568
  learning_rate=0.1    best-thr Macro-F1=0.9569
  max_leaf_nodes=15     best-thr Macro-F1=0.9568
  max_leaf_nodes=31     best-thr Macro-F1=0.9568
  max_leaf_nodes=63     best-thr Macro-F1=0.9569
  max_iter=150    best-thr Macro-F1=0.9569
  max_iter=300    best-thr Macro-F1=0.9568
  max_iter=600    best-thr Macro-F1=0.9568
  l2_regularization=0.0    best-thr Macro-F1=0.9569
  l2_regularization=1.0    best-thr Macro-F1=0.9568
  l2_regularization=5.0    best-thr Macro-F1=0.9569
-- S4_gbdt_hparams done in 15.4s

########## S5_seed_stability ##########

=== S5 / S1. split-seed stability (full blend) ===
NOTE: held-out base/pool dumps exist only for seed 0; other seeds are skipped to avoid invalid (misaligned) numbers. Re-dump per seed for a real sweep.
  seed 0: select-thr=0.9568  best-thr=0.9568  AUC=0.9918  thr*=0.5029
  seed 1: SKIPPED (no matching base/pool dump; would be invalid)
  seed 2: SKIPPED (no matching base/pool dump; would be invalid)
  seed 3: SKIPPED (no matching base/pool dump; would be invalid)
  seed 4: SKIPPED (no matching base/pool dump; would be invalid)
-- S5_seed_stability done in 1.3s

=== BATCH DONE in 2.7 min ===
```

## JSON

```json
[
  {
    "experiment": "main_table",
    "rows": [
      {
        "id": "M0",
        "name": "structural baseline",
        "threshold": 0.4135492742061615,
        "macro_f1": 0.8667129911025757,
        "macro_f1_best": 0.9190068452526642,
        "f1": 0.8763349812897763,
        "accuracy": 0.8674076026474551,
        "precision": 0.8210538437915856,
        "recall": 0.9395976102618169,
        "roc_auc": 0.9578996758680718,
        "pr_auc": 0.9682814389008481
      },
      {
        "id": "M1",
        "name": "GNN base only",
        "fusion": "linear",
        "threshold": 0.5035887956619263,
        "macro_f1": 0.9529803087945109,
        "macro_f1_best": 0.9533839590815649,
        "f1": 0.9527627397905143,
        "accuracy": 0.952981315527441,
        "precision": 0.9572125332545078,
        "recall": 0.9483541263984069,
        "roc_auc": 0.9898777725900737,
        "pr_auc": 0.9906764451004536
      },
      {
        "id": "M2",
        "name": "+ SSL pool",
        "fusion": "linear",
        "threshold": 0.5035765767097473,
        "macro_f1": 0.9546204148679052,
        "macro_f1_best": 0.9548259348226138,
        "f1": 0.9544164153857468,
        "accuracy": 0.954621331927605,
        "precision": 0.9587458258222761,
        "recall": 0.9501259298307269,
        "roc_auc": 0.990709927115734,
        "pr_auc": 0.991236571489337
      },
      {
        "id": "M3",
        "name": "linear anchor (+n2v MAX)",
        "fusion": "linear",
        "threshold": 0.502393938601017,
        "macro_f1": 0.955499411765308,
        "macro_f1_best": 0.9556301769871096,
        "f1": 0.9553501902649016,
        "accuracy": 0.9554999121419786,
        "precision": 0.9585753456968482,
        "recall": 0.9521466643237861,
        "roc_auc": 0.9912479136228596,
        "pr_auc": 0.9917462369169695
      },
      {
        "id": "M4",
        "name": "full meta-stack (blend)",
        "fusion": "blend",
        "threshold": 0.5019182562828064,
        "macro_f1": 0.9568029877081189,
        "macro_f1_best": 0.9568393561532867,
        "f1": 0.9567220233554369,
        "accuracy": 0.956803139459966,
        "precision": 0.958521958962902,
        "recall": 0.9549288350026357,
        "roc_auc": 0.9917940083297754,
        "pr_auc": 0.9923183085273903
      }
    ]
  },
  {
    "experiment": "e1",
    "fusion": "blend",
    "full": 0.9568393561532867,
    "leave_one_out": [
      {
        "variant": "full",
        "removed": null,
        "mf1": 0.9568393561532867,
        "delta": 0.0
      },
      {
        "variant": "loo",
        "removed": "base",
        "mf1": 0.9561801141147542,
        "delta": -0.0006592420385325148
      },
      {
        "variant": "loo",
        "removed": "pool",
        "mf1": 0.9558365208884225,
        "delta": -0.0010028352648642214
      },
      {
        "variant": "loo",
        "removed": "n2v_mean",
        "mf1": 0.9568759846159952,
        "delta": 3.662846270846565e-05
      },
      {
        "variant": "loo",
        "removed": "n2v_max",
        "mf1": 0.9560194804734066,
        "delta": -0.0008198756798801776
      },
      {
        "variant": "loo",
        "removed": "content_mean",
        "mf1": 0.9569421393082449,
        "delta": 0.0001027831549581526
      },
      {
        "variant": "loo",
        "removed": "content_max",
        "mf1": 0.956832287702069,
        "delta": -7.068451217784322e-06
      },
      {
        "variant": "loo",
        "removed": "overlap",
        "mf1": 0.9567663788816957,
        "delta": -7.297727159105705e-05
      },
      {
        "variant": "loo",
        "removed": "coauthor",
        "mf1": 0.9568397204807164,
        "delta": 3.643274296694088e-07
      },
      {
        "variant": "loo",
        "removed": "cociteauthor",
        "mf1": 0.9569639363238089,
        "delta": 0.00012458017052219272
      },
      {
        "variant": "loo",
        "removed": "nc",
        "mf1": 0.9568979835949081,
        "delta": 5.862744162132838e-05
      },
      {
        "variant": "loo",
        "removed": "is_cold",
        "mf1": 0.9568393561532867,
        "delta": 0.0
      }
    ],
    "cumulative": [
      {
        "added": "base",
        "mf1": 0.9532447329487846
      },
      {
        "added": "pool",
        "mf1": 0.9547746858233631
      },
      {
        "added": "n2v_mean",
        "mf1": 0.9550739462896274
      },
      {
        "added": "n2v_max",
        "mf1": 0.9561731402682392
      },
      {
        "added": "content_mean",
        "mf1": 0.9562020505356328
      },
      {
        "added": "content_max",
        "mf1": 0.9562025359052826
      },
      {
        "added": "overlap",
        "mf1": 0.9566856313296835
      },
      {
        "added": "coauthor",
        "mf1": 0.956707674029275
      },
      {
        "added": "cociteauthor",
        "mf1": 0.9568542770130019
      },
      {
        "added": "nc",
        "mf1": 0.9568393561532867
      },
      {
        "added": "is_cold",
        "mf1": 0.9568393561532867
      }
    ]
  },
  {
    "experiment": "a2_fusion",
    "rows": [
      {
        "fusion": "linear",
        "threshold": 0.502393938601017,
        "macro_f1": 0.955499411765308,
        "macro_f1_best": 0.9556301769871096,
        "f1": 0.9553501902649016,
        "accuracy": 0.9554999121419786,
        "precision": 0.9585753456968482,
        "recall": 0.9521466643237861,
        "roc_auc": 0.9912479136228596,
        "pr_auc": 0.9917462369169695
      },
      {
        "fusion": "gbdt",
        "threshold": 0.5058943933079566,
        "macro_f1": 0.9567070476053243,
        "macro_f1_best": 0.9570886729484174,
        "f1": 0.9565083077737814,
        "accuracy": 0.9567079599367422,
        "precision": 0.9609399246286854,
        "recall": 0.9521173783166403,
        "roc_auc": 0.9918769015127584,
        "pr_auc": 0.9924081002366141
      },
      {
        "fusion": "blend",
        "threshold": 0.5019182562828064,
        "macro_f1": 0.9568029877081189,
        "macro_f1_best": 0.9568393561532867,
        "f1": 0.9567220233554369,
        "accuracy": 0.956803139459966,
        "precision": 0.958521958962902,
        "recall": 0.9549288350026357,
        "roc_auc": 0.9917940083297754,
        "pr_auc": 0.9923183085273903
      }
    ]
  },
  {
    "experiment": "e4",
    "members": [
      {
        "member": "drop",
        "threshold": 0.5018340349197388,
        "macro_f1": 0.952329464157021,
        "macro_f1_best": 0.9524467642225309,
        "f1": 0.9522230130834538,
        "accuracy": 0.9523297018684472,
        "precision": 0.9543589215585333,
        "recall": 0.950096643823581,
        "roc_auc": 0.9898939318473772,
        "pr_auc": 0.990390383072744
      },
      {
        "member": "crossview",
        "threshold": 0.5033606290817261,
        "macro_f1": 0.9516042142165508,
        "macro_f1_best": 0.9517658118229237,
        "f1": 0.9514256319811876,
        "accuracy": 0.951604873191589,
        "precision": 0.9549625302413407,
        "recall": 0.9479148362912201,
        "roc_auc": 0.9896580012445413,
        "pr_auc": 0.9901807031181314
      },
      {
        "member": "meta",
        "threshold": 0.5041659474372864,
        "macro_f1": 0.9514648742923254,
        "macro_f1_best": 0.9517509414574483,
        "f1": 0.9512569945367245,
        "accuracy": 0.9514657646576465,
        "precision": 0.955366505678881,
        "recall": 0.9471826861125754,
        "roc_auc": 0.9896197739182,
        "pr_auc": 0.9901233092515801
      },
      {
        "member": "ensemble",
        "threshold": 0.5006455183029175,
        "macro_f1": 0.9524101520206061,
        "macro_f1_best": 0.9524761314736507,
        "f1": 0.9523460410557185,
        "accuracy": 0.9524102383880981,
        "precision": 0.9536324660832795,
        "recall": 0.951063082059392,
        "roc_auc": 0.9900457913643993,
        "pr_auc": 0.990498730448531
      }
    ]
  },
  {
    "experiment": "e2",
    "fusion": "blend",
    "threshold": 0.502892017364502,
    "overlap": [
      {
        "bin": "0",
        "n": 85716,
        "pos_rate": 0.22117224322180223,
        "mf1": 0.9177536823597597
      },
      {
        "bin": "1",
        "n": 15796,
        "pos_rate": 0.9271967586730818,
        "mf1": 0.7525504674931569
      },
      {
        "bin": "2-3",
        "n": 16528,
        "pos_rate": 0.9820304937076476,
        "mf1": 0.6141662549838033
      },
      {
        "bin": "4-7",
        "n": 12251,
        "pos_rate": 0.9932250428536445,
        "mf1": 0.5218707313371349
      },
      {
        "bin": "8+",
        "n": 6293,
        "pos_rate": 0.9993643731129827,
        "mf1": 0.4998410427594977
      }
    ],
    "coauthor": [
      {
        "bin": "0",
        "n": 96989,
        "pos_rate": 0.2981059707801916,
        "mf1": 0.9296835812064237
      },
      {
        "bin": "1",
        "n": 22131,
        "pos_rate": 0.99204735438977,
        "mf1": 0.5239767699115044
      },
      {
        "bin": "2-3",
        "n": 10356,
        "pos_rate": 0.996620316724604,
        "mf1": 0.49915364898196063
      },
      {
        "bin": "4-7",
        "n": 4200,
        "pos_rate": 0.9990476190476191,
        "mf1": 0.4997617913292044
      },
      {
        "bin": "8+",
        "n": 2908,
        "pos_rate": 0.999656121045392,
        "mf1": 0.4999140154772141
      }
    ],
    "cociteauthor": [
      {
        "bin": "0",
        "n": 53520,
        "pos_rate": 0.06750747384155456,
        "mf1": 0.8742917969130666
      },
      {
        "bin": "1",
        "n": 12770,
        "pos_rate": 0.3198120595144871,
        "mf1": 0.9119933933777815
      },
      {
        "bin": "2-3",
        "n": 12716,
        "pos_rate": 0.5900440390059767,
        "mf1": 0.9049540209549629
      },
      {
        "bin": "4-7",
        "n": 13189,
        "pos_rate": 0.8000606566077793,
        "mf1": 0.8778593165619981
      },
      {
        "bin": "8+",
        "n": 44389,
        "pos_rate": 0.9583455360562302,
        "mf1": 0.7934553477441529
      }
    ],
    "nc": [
      {
        "bin": "0",
        "n": 51701,
        "pos_rate": 0.039631728593257386,
        "mf1": 0.7796529673478176
      },
      {
        "bin": "1",
        "n": 10962,
        "pos_rate": 0.20954205436964057,
        "mf1": 0.8641776556928878
      },
      {
        "bin": "2-3",
        "n": 10801,
        "pos_rate": 0.5095824460698084,
        "mf1": 0.888787369792092
      },
      {
        "bin": "4-7",
        "n": 12667,
        "pos_rate": 0.7845583010973396,
        "mf1": 0.8724646872869237
      },
      {
        "bin": "8+",
        "n": 50453,
        "pos_rate": 0.9613699879095395,
        "mf1": 0.7871766563558944
      }
    ]
  },
  {
    "experiment": "e3",
    "fusion": "blend",
    "threshold": 0.502892017364502,
    "author_ref_degree": [
      {
        "bin": "0",
        "n": 0
      },
      {
        "bin": "1-2",
        "n": 104,
        "pos_rate": 0.5,
        "mf1": 0.8003072196620584
      },
      {
        "bin": "3-5",
        "n": 240,
        "pos_rate": 0.5,
        "mf1": 0.937316083648204
      },
      {
        "bin": "6-10",
        "n": 984,
        "pos_rate": 0.5,
        "mf1": 0.9715304844529496
      },
      {
        "bin": "11-25",
        "n": 8430,
        "pos_rate": 0.5,
        "mf1": 0.9686779409115475
      },
      {
        "bin": "26+",
        "n": 126826,
        "pos_rate": 0.5,
        "mf1": 0.9560971650247196
      }
    ],
    "total_connectivity": [
      {
        "bin": "0",
        "n": 51701,
        "pos_rate": 0.039631728593257386,
        "mf1": 0.7796529673478176
      },
      {
        "bin": "1",
        "n": 10962,
        "pos_rate": 0.20954205436964057,
        "mf1": 0.8641776556928878
      },
      {
        "bin": "2-3",
        "n": 10801,
        "pos_rate": 0.5095824460698084,
        "mf1": 0.888787369792092
      },
      {
        "bin": "4-7",
        "n": 12667,
        "pos_rate": 0.7845583010973396,
        "mf1": 0.8724646872869237
      },
      {
        "bin": "8+",
        "n": 50453,
        "pos_rate": 0.9613699879095395,
        "mf1": 0.7871766563558944
      }
    ]
  },
  {
    "experiment": "e6",
    "importance": [
      {
        "signal": "base",
        "importance": 0.1407681153440464,
        "std": 0.0009480323974563753
      },
      {
        "signal": "n2v_max",
        "importance": 0.016733899048833156,
        "std": 0.00028174776857095736
      },
      {
        "signal": "pool",
        "importance": 0.015893711283758827,
        "std": 0.0003613143559025977
      },
      {
        "signal": "content_max",
        "importance": 0.003170680941503323,
        "std": 5.915634877141598e-05
      },
      {
        "signal": "n2v_mean",
        "importance": 0.0002082012242460296,
        "std": 1.003809924192264e-05
      },
      {
        "signal": "overlap",
        "importance": 0.00017454021989415924,
        "std": 4.3152349023160775e-06
      },
      {
        "signal": "nc",
        "importance": 0.0001296772920788447,
        "std": 1.3211387098878362e-05
      },
      {
        "signal": "coauthor",
        "importance": 0.00010529100477643105,
        "std": 1.7381912849035137e-05
      },
      {
        "signal": "cociteauthor",
        "importance": 7.534611393005264e-05,
        "std": 4.579517082131057e-06
      },
      {
        "signal": "content_mean",
        "importance": 7.49905881844315e-05,
        "std": 8.768998558248275e-06
      },
      {
        "signal": "is_cold",
        "importance": 5.432161512608502e-06,
        "std": 2.8992959068823116e-06
      }
    ]
  },
  {
    "experiment": "e8",
    "thr_select": 0.5019182562828064,
    "thr_best": 0.502892017364502,
    "sweep": [
      {
        "offset": -0.1,
        "threshold": 0.402892017364502,
        "mf1": 0.8961168091910298
      },
      {
        "offset": -0.05,
        "threshold": 0.45289201736450196,
        "mf1": 0.9379675999609869
      },
      {
        "offset": -0.02,
        "threshold": 0.48289201736450194,
        "mf1": 0.9531511950549629
      },
      {
        "offset": -0.01,
        "threshold": 0.49289201736450194,
        "mf1": 0.9558933751336329
      },
      {
        "offset": 0.0,
        "threshold": 0.502892017364502,
        "mf1": 0.9568393561532867
      },
      {
        "offset": 0.01,
        "threshold": 0.512892017364502,
        "mf1": 0.955433548218257
      },
      {
        "offset": 0.02,
        "threshold": 0.522892017364502,
        "mf1": 0.9522528612886583
      },
      {
        "offset": 0.05,
        "threshold": 0.552892017364502,
        "mf1": 0.9355770307397477
      },
      {
        "offset": 0.1,
        "threshold": 0.6028920173645019,
        "mf1": 0.894884463236657
      }
    ]
  },
  {
    "experiment": "s2_blend",
    "rows": [
      {
        "blend_w": 0.0,
        "mf1_best": 0.9556301769871096
      },
      {
        "blend_w": 0.3,
        "mf1_best": 0.9564736717652491
      },
      {
        "blend_w": 0.5,
        "mf1_best": 0.9568393561532867
      },
      {
        "blend_w": 0.55,
        "mf1_best": 0.9570008125194334
      },
      {
        "blend_w": 0.6,
        "mf1_best": 0.9571545427358539
      },
      {
        "blend_w": 0.65,
        "mf1_best": 0.9572204590972554
      },
      {
        "blend_w": 0.7,
        "mf1_best": 0.9572570721216489
      },
      {
        "blend_w": 1.0,
        "mf1_best": 0.9570886729484174
      }
    ]
  },
  {
    "experiment": "s3_linw",
    "rows": [
      {
        "weights": [
          0.44,
          0.11,
          0.45
        ],
        "mf1_best": 0.9556301769871096
      },
      {
        "weights": [
          0.6,
          0.1,
          0.3
        ],
        "mf1_best": 0.9556819117178799
      },
      {
        "weights": [
          0.5,
          0.0,
          0.5
        ],
        "mf1_best": 0.9548113300594006
      },
      {
        "weights": [
          0.34,
          0.33,
          0.33
        ],
        "mf1_best": 0.9543797212902101
      }
    ]
  },
  {
    "experiment": "s4_gbdt",
    "rows": [
      {
        "param": "learning_rate",
        "value": 0.03,
        "mf1_best": 0.9569125369114783
      },
      {
        "param": "learning_rate",
        "value": 0.05,
        "mf1_best": 0.9568393561532867
      },
      {
        "param": "learning_rate",
        "value": 0.1,
        "mf1_best": 0.9568836689881627
      },
      {
        "param": "max_leaf_nodes",
        "value": 15,
        "mf1_best": 0.9568104601259837
      },
      {
        "param": "max_leaf_nodes",
        "value": 31,
        "mf1_best": 0.9568393561532867
      },
      {
        "param": "max_leaf_nodes",
        "value": 63,
        "mf1_best": 0.9569273611146254
      },
      {
        "param": "max_iter",
        "value": 150,
        "mf1_best": 0.9568543755383188
      },
      {
        "param": "max_iter",
        "value": 300,
        "mf1_best": 0.9568393561532867
      },
      {
        "param": "max_iter",
        "value": 600,
        "mf1_best": 0.9568393561532867
      },
      {
        "param": "l2_regularization",
        "value": 0.0,
        "mf1_best": 0.9569125868748485
      },
      {
        "param": "l2_regularization",
        "value": 1.0,
        "mf1_best": 0.9568393561532867
      },
      {
        "param": "l2_regularization",
        "value": 5.0,
        "mf1_best": 0.9569199102993633
      }
    ]
  },
  {
    "experiment": "cross_seed",
    "rows": [
      {
        "seed": 0,
        "mf1_select_thr": 0.9568029877081189,
        "mf1_best": 0.9568393561532867,
        "auc": 0.9917940083297754,
        "thr_star": 0.502892017364502
      }
    ],
    "note": "only seed 0 valid; re-dump base/pool per seed for a real sweep"
  }
]
```
