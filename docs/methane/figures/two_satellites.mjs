// The figures of 'ftm_two_satellites.md': written by geobench's reports/ftm-one-model/draw.py.
const DATA = JSON.parse(`{"rate":1500.0,"noise":0.03,"offset":0.1,"ways":{"alone":{"holds":0.4267,"bar":0.03,"off":0.1043},"noise":{"holds":0.4263,"bar":0.02121,"off":0.07382},"offset":{"holds":0.946,"bar":0.0738,"off":0.07382}},"mornings":{"said":[[1340.0,1414.0,1245.0,1501.0,1718.0,1550.0,1456.0,1686.0,1563.0,1544.0,1420.0,1805.0,1176.0,1719.0,1524.0,1220.0,1580.0,1399.0,1601.0,1462.0,1359.0,1355.0,1580.0,1703.0,1431.0,1362.0,1507.0,1494.0,1504.0,1202.0],[1139.0,1629.0,1651.0,1503.0,1448.0,1502.0,1515.0,1447.0,1817.0,1830.0,1734.0,1332.0,1349.0,1240.0,1613.0,1500.0,1511.0,1522.0,1587.0,1571.0,1366.0,1679.0,1751.0,1396.0,1612.0,1345.0,1558.0,1360.0,1319.0,1375.0]],"alone":[[1340.0,1414.0,1245.0,1501.0,1718.0,1550.0,1456.0,1686.0,1563.0,1544.0,1420.0,1805.0,1176.0,1719.0,1524.0,1220.0,1580.0,1399.0,1601.0,1462.0,1359.0,1355.0,1580.0,1703.0,1431.0,1362.0,1507.0,1494.0,1504.0,1202.0],[45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0,45.0]],"noise":[[1239.0,1522.0,1448.0,1502.0,1583.0,1526.0,1486.0,1566.0,1690.0,1687.0,1577.0,1569.0,1263.0,1479.0,1569.0,1360.0,1545.0,1461.0,1594.0,1516.0,1363.0,1517.0,1666.0,1550.0,1521.0,1353.0,1532.0,1427.0,1411.0,1288.0],[31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82,31.82]],"offset":[[1239.0,1522.0,1448.0,1502.0,1583.0,1526.0,1486.0,1566.0,1690.0,1687.0,1577.0,1569.0,1263.0,1479.0,1569.0,1360.0,1545.0,1461.0,1594.0,1516.0,1363.0,1517.0,1666.0,1550.0,1521.0,1353.0,1532.0,1427.0,1411.0,1288.0],[93.24,112.2,107.2,110.9,116.4,112.5,109.8,115.2,123.7,123.5,116.0,115.4,94.78,109.3,115.4,101.3,113.8,108.1,117.1,111.8,101.5,111.9,122.0,114.1,112.2,100.9,112.9,105.8,104.8,96.51]]},"learned":[{"count":1,"difference":0.04064,"mean":0.07071,"leak":0.07382},{"count":2,"difference":0.02935,"mean":0.07071,"leak":0.07382},{"count":3,"difference":0.02414,"mean":0.07071,"leak":0.07382},{"count":5,"difference":0.01881,"mean":0.07071,"leak":0.07382},{"count":10,"difference":0.01336,"mean":0.07071,"leak":0.07382},{"count":20,"difference":0.009466,"mean":0.07071,"leak":0.07382}],"waits":{"minutes":[0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0,10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0,18.0,19.0,20.0],"of":[{"far":1000.0,"wind":3.03,"off":0.172,"again":[1.0,0.733,0.358,0.0544,-0.145,-0.256,-0.276,-0.244,-0.225,-0.201,-0.175,-0.153,-0.124,-0.047,0.00839,0.0379,0.0522,0.118,0.17,0.211,0.239],"two":[0.172,0.16,0.141,0.124,0.112,0.105,0.104,0.107,0.108,0.109,0.111,0.111,0.113,0.117,0.12,0.123,0.125,0.13,0.135,0.137,0.133]},{"far":2000.0,"wind":3.29,"off":0.133,"again":[1.0,0.796,0.459,0.177,-0.0214,-0.155,-0.231,-0.272,-0.281,-0.292,-0.288,-0.266,-0.216,-0.16,-0.11,-0.0449,0.0312,0.113,0.137,0.0712,-0.000667],"two":[0.133,0.126,0.114,0.103,0.0939,0.0873,0.0829,0.0802,0.0794,0.0788,0.0793,0.0808,0.0839,0.0869,0.0891,0.0913,0.0935,0.0964,0.097,0.0949,0.0951]},{"far":4000.0,"wind":3.5,"off":0.0894,"again":[1.0,0.86,0.572,0.271,0.0164,-0.167,-0.285,-0.347,-0.361,-0.336,-0.289,-0.22,-0.144,-0.0733,-0.00912,0.0582,0.0939,0.0849,0.0774,0.104,0.136],"two":[0.0894,0.086,0.0789,0.071,0.0636,0.0575,0.0532,0.0508,0.05,0.0509,0.0531,0.0561,0.0592,0.0616,0.0635,0.0656,0.0668,0.0666,0.0678,0.0704,0.0724]}]},"clouds":{"ignored":{"B":{"rate":977.4,"bar":19.85,"lifts":[3.414e-05],"used":4150},"both":{"rate":1458.0,"bar":5.17,"lifts":[2.646e-05,-5.046e-06],"used":4150}},"widened":{"B":{"rate":1431.0,"bar":23.97,"lifts":[2.566e-05],"used":3300},"both":{"rate":1490.0,"bar":5.226,"lifts":[2.381e-05,2.104e-05],"used":3300}},"dropped":{"B":{"rate":1509.0,"bar":24.6,"lifts":[2.35e-05],"used":3300},"both":{"rate":1493.0,"bar":5.232,"lifts":[2.35e-05,2.474e-05],"used":3300}},"missed":{"B":{"rate":1382.0,"bar":23.56,"lifts":[2.453e-05],"used":3500},"both":{"rate":1487.0,"bar":5.222,"lifts":[2.402e-05,1.614e-05],"used":3500}}},"picture":{"values":"AP4rAXULAgSHBs/6NgaBAXYE+hIO/48Nsfpj9+sDAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAN33mQVW/e37ZP0cCUP1QQHs/aYEePPHA/gGBQDN/BALfwRLBssJkfZcAK/8Fg67/u0AAPq/+DD6wAzbBOnqHPKjDZ4O1grO9FcPrwh//nYCAgxFBHf9x/yaCTQAjQlADLgEEfTYA+n/egOH+vD2/vkn84MELPgD/O8OHvy0AsDuWgbGBQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAP6IMMK+pb9rUBORB6/U8S9PbCAb4MGAEf63z9O/rH+FLzdwNMAxL9IPvQBIMiAwE/A2T4NgKK9Mr70AJ2CYQJfwTK+esQUA5X/rTsz//8/GUMUgVHCGIBUAUN9DD7zQEM7XX7WvsWFKwKBwI/9loIbw23/Zb5y+/B/8n42/pLBfX7fvQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAASvs8ABIF6/dGCEH8JAREBIn4NPMi6z4JsAUKC7v3qwAu/sEK/+/RDMoGnu4hE53wbgZt6I4Bhgf3/Q0CVAIm/mbugQyuCI4B/xIPAgn7we29DsoADwP8+Qbxgev/ASX1+v+o/Lj/bOujBKsDUO/S9EAJBvbqAqP74gKo/r76BgkPBQH8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHUEkwhs+O37oRsBAFwNr+x+DkURYg+R+CUCGv/x84H0vAELCBAJE/72Ad7umgyYDEUBsBFo9qj1hgAYGk4Ndwq+Co8DxfORDKMKlfN19zv+BwTLCKgM4v+zEDry0AWb+ykJugulFgkENgzb+ysFxQ+f9YoAsgar+Zv5CO6hAwAQ5P2t8wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD38pwIOwWU8B76PftR89kH//3b+6QJ2Adh6ykKhv5j9Pbq3Pgy+BcMB/xpBPUNzQMHDar6RvwiA5QHWv6RF+8HEgdCHcEUHf48C4YF6/h9FcwHDfDdFsIOJgTdAmbxuPeVB6j2gwraA70JaBL4Ce0EMwa9608JOggA+goNpAZZ8OAB7vYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAzwAqB0/xNPaV/hUJfgr7+jcDGvPkAggHGQFc6UgFxPc99QEKYxon/LMGIwmiEQgHl/cRDOUMIwQbB3gSTvyqC5kNzQZY/SP5NwnGBTAYkAEW+3wL0glTFnYEMwcnBQ0KYP3aAXQGZwMo9ggTPv3SBYMLC/lUAw8AMPnxA337nu5VCPkEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE4A+PITEYsPiwKHA7IQBgB+AUwQz//b+rX+Gf257joG1ggOAVYFWAQBIQj5EgdD/5D6SgBSAkvsfv60C1b4x/cwAYEC/AE1Fk0PpA9VCSIOTwe/5scVoQX058MCWwByFq71wQ3tDTMCtgBvAYn8yQsH8/8HCRD7AGv5MAIMBdH60vrA7wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABV9AICBwD0/1wHM/oACs4IiQpo+1wKFREBCzsCfwtaA3sR/P5BBGABkg06B+wHThjp8UYTVQUbBasBwBAsDY4KkQP/ENj7dxFOFbwQVA8XE5cacxUZG70Vugm9CP0DdRGGDBYKRghECxkMaQNkAhIFvwDx+BngFwUy9tcMqAgVBbr7JvUAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAfwErCbAKxQQ1EMkAbv14E9UYKve8EnP+NxoCHNMMUQWBIfIHTxP8EUgTZhSuC6sBLxEcHVkc8hX0GcISrgOvFscPgA+jHeYDhBcODuAWvBjpBXgYYxs1BRYWgQ8wA6UZ4BxOFvQbdQebBFoDGRgEB5/waPUPDFwKJwtLAVgP1AyT/NP6AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABoiCRWQI60b5BQfGOQL3homFl0X6RmeE/oU+BwHDBQSXRyIH30vbxgoA38R5ymMIPoawB79G/MeYw3qCyUloh3HHQIGAyVwFt0cDiNfC3UXghnHGowNwh71Cx8SrgN7GbYZZRa+GUgDF/udA4j++fM5+tb2VPoGDyECogBHG4QaRg+9BgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAzG/ohZCASKZAchgjEIz8U+R7KIskn+Bw/E4QcUiO3Bd0WgBrZLYsdOSFgKqkZBx33Iq8ZmQl5H64fOhsFI80YjyCcB8ErZis4EL0aEgseIIAWax3fG1onRidyD6kNjR/T9UAORydAA30AfgPY7M/uXv0rDzcKzk+dd3d4Fnkncfh8024AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKTHPM+9MHDi2PJAkwTKCIqcuPS0vHXcp7CGDHec5hiRyMoYeLRCoJWEhdh8OJdU2+jW+IAAngxdGE+gbMS24LGwsoRcIGw8h+wwWHdURUCFAJaMpRig/K7Yc6iK1CV8NNf0xKpUTZfpxAV4EO/rD8BsEq/Xs73NThmYSdsBs+WjWZT93AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABFDYC8qH5JM6jYIKM8hSS/nI3AjmzDOLlUvCTy1IKAvSy38GOgkqTTQMrowdxcXHuUdISK8F1oaXSHqGicaaSU3FSIUoCsgFkUgsx+pHRkydChfF7obZRhIKUAQKA6lExkhBCWuLrz7JgjK/f72if+ABkYKdAAM+p4LvwZ38a4DuhI5CwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADVF+AS9x3eFtUenCKuKM4jtiR7K5IHESbpKbkbOyPRHtgcLxidH9MqFihfM7ck4Rz9J28tPhSDCi8aoSPNHSQdgCdqJpU0ZywAJIobZg0KFrkZLBJPD0gS2ggOF4EInSK/EQoDjh759zoFst+CC9MBt+8JEmMLzRQmBK31HPHaDmL31PcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA5AJLBSsi9SO7EmULahqAG1UqCxdUCkEnABmHJuQGBBhvEwACiwclGoIFPBagF/cYTzAIDX0zkR8BFJYDXBM8JXwDzxmsE/sE6SDFBCj21xItFvQXnBNQEXEfwhTJFiEiNRXHB5cc5w7//mnv6fuyAlIFZP0L+gsVWg7S+cH8wfdN+CkBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHUXlgvKDGv3swc0AkfuPRs9EfEN8w3rAIAPSP7/IdsGiwX/E5wXuwvE/tgOfQrh+wYKww04GvwQOwvzDVQGNCYJCCgGtxfmD8AdJQ3HFHQIBRtYBYUYihAB+WQbvCIkETMJGhBIG8r4bgmQBHwVuvvCB8f4Xvh69yEGxwe0CuADyQYR+AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABm+AAOLgdK9sgMYAeW4+gWBwOE/ubyshejDG4Bl/abDkcUmgdLCZn53QEeDHwWUwp4CTAJAw8iCrcbTgRHDbAPOQAqAkcMxhaRFNkJDxDH/5QLKhNPA9AKyfR8+44glQRkD9Ac7/3R+K33c/t5ALr/0wuvAIvse/od/4j+iQGFC3ULwwMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA7/tvC78B8vaD/Nz/GgHCAuwBeQDl/cIQTf/hBb0A8O9j/CwDnAvICcL8sO+6/5oKfhA79Vv9ZwzHA/YPcP9++8MPswnD94UCzRKcBkcASAl3/jj9zffWB5325Q+3FRkMGBGg/74Befsh/pUJ4Adb9N3wSQhj+KgKrfy3D3/1QvmrCCANAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPYIfAYX9AsGA/aW8iMNgQ2C/roJ4QtgAy4BCgVo/j0EkuzwANrqWf87/PrjzAB6AT0EbAeSEYgTBw5dCEQMJf1z6CwDPABP/kIA1/1+8aX7WAD2/7782w6AHLgDOA/kE6T4Mf2HEygGvvzbAaQIv+8l+8EBouuVAQb35wWPE2Pz5gnHBQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACOEH4NoPrd+pTv5/0+FQQKhAZs96YBev4w/bcLgAHtA+v7XQUW5uYPLAW0AGn9W/dxDF/zZQCqBT8CdQ9DBVoE8P5+/eL7tAM37CAMtAYuD3YEaxEP+rgRZPc2DAkT6RYCDdINAwIzBKUCww5X90z///m7AmkUyQiL/zv5t/+aBrQBFfAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAzu3w9DgCzvva6Ij8FhAFAFMAbwBaA4ryA/aEDGUCOvBOB20BHuyeC0n/mAOoBzD2F/M3Cc4BegVaDeUDO+1REwfzLwvXAPgE0BaQCxv/+AUsAa0CDfshCfATtPfD/kAIlvo89oEGJfRjA10Z1/AO+TPz6v8AAj0CUxXP+1X+wPZY/HIaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJDv299187H17A6C8mQCsw96CBAN1PxW+2H/pwCL8U4GKAF+B7AEgf/aBeP54fuh/Hv5pPZEABAJvfYRByP/ePaS/EoBqgS/C+MHQAoq9p8I/P7pEmIL9wG2B8QCMgR9C7j9VQOXDH4PdAZCCi8N2P1l+j4BJAIp+377Zfv972QILQ2o7gAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADFDan+GwD+CK8KcQFe/5j2FAgiBtcHxgO8DVP9Ff9B8/EA3/rA99bg7/bJEU3tGgtx/SgFTgx297IKxAIlDDb8ewSfEXb/4gLmBCH2UAo6BKMGDxm99eALhgWdChYERghd93sE0Q8YB9EOvACwAtAACvwYEgb58vjbBjz/+QUlA7sFAhcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA8w5FAjwDHQWBFtr+7PvB+Bj/DQxnA2ADPf46A4MClvJZAJkDaPtTAzvzkxQLBU0H2vkjAMsN/wFUC3D89PLcCfj46ftg8yUR3QXEAnIKdvr+9938Cvbr+hb5/PwDBe8QOgVv+MDx","scale":8.6,"rows":24,"columns":83},"flags":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]}`);
const COLOURS = `html { --paper: #ffffff; --panel: #E4ECEF; --ink: #0E1E28; --muted: #4E616C; --rule: #C6D3D9; --f1: #eb6834; --f2: #8a5cd0; --f3: #1baa7a; --f4: #2a78d6; }
html.dark { --paper: #1c1917; --panel: #12212A; --ink: #DAE5EA; --muted: #8DA1AB; --rule: #23353F; --f1: #e76624; --f2: #9887ef; --f3: #00a888; --f4: #338ced; }`;
// ---- small tools
const make = (tag, parent, name = "", text = "") => { const e = document.createElement(tag); e.className = name; e.textContent = text; parent.append(e); return e; };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const num = (v, d = 1) => v.toFixed(d).replace(/^-(?=[0.]*$)/, "").replace("-", "−");
const count = (v) => (Math.round(v) || 0).toLocaleString("en-US").replace("-", "−");
const ink = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function say(node, ...parts) {   // strings, and [value] in bold
  node.replaceChildren();
  for (const p of parts) Array.isArray(p) ? make("b", node, "", p[0]) : node.append(p);
}
function slider(parent, words, low, high, step, value, show) {
  const label = make("label", parent), text = make("span", label), input = make("input", label);
  Object.assign(input, { type: "range", min: low, max: high, step }); input.value = value;
  const put = () => say(text, words + " ", [show(+input.value)]);
  input.setAttribute("aria-label", words); put();
  return { input, get value() { return +input.value; }, set value(v) { input.value = v; put(); }, put };
}
const button = (parent, words, act) => { const b = make("button", parent, "", words); b.type = "button"; b.onclick = act; return b; };
function key(parent, entries) {   // [colour, words, "dot" | "band"]
  const row = make("div", parent, "key");
  for (const [colour, words, kind] of entries) { const s = make("span", row, kind === "dot" ? "dot" : "", words); s.style.setProperty("--k", `var(--${colour})`); if (kind === "band") { s.style.setProperty("--h", "9px"); s.style.setProperty("--o", "0.25"); } }
  return row;
}
// an SVG that is drawn again when its width changes; `draw(W)` returns [height, markup]
function plot(parent, alt, draw) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); parent.append(svg);
  svg.setAttribute("role", "img"); svg.setAttribute("aria-label", alt);
  let width = 0;
  const redraw = () => { const W = svg.clientWidth || svg.parentNode.clientWidth; if (!W) return; width = W; const [H, inside] = draw(W); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px"; svg.innerHTML = inside; };
  new ResizeObserver(() => { if (svg.clientWidth !== width) redraw(); }).observe(svg);
  return { svg, redraw };
}
const at = (svg, e) => { const b = svg.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
function hover(svg, move, leave) { svg.style.touchAction = "pan-y"; const go = (e) => move(...at(svg, e)); svg.addEventListener("pointermove", go); svg.addEventListener("pointerdown", go); svg.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") leave(); }); }
const path = (xs, ys) => { let s = "M"; for (let i = 0; i < xs.length; i++) s += (i ? "L" : "") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); return s; };
const area = (xs, lo, hi) => path([...xs, ...[...xs].reverse()], [...hi, ...[...lo].reverse()]) + "Z";
const line = (d, colour, w = 2, more = "") => `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linejoin="round" ${more}/>`;
const fill = (d, colour, o = 0.18) => `<path d="${d}" fill="var(--${colour})" opacity="${o}"/>`;
const dot = (x, y, colour = "ink", r = 3.2) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="var(--${colour})" stroke="var(--paper)" stroke-width="1"/>`;
const text = (x, y, s, anchor = "middle", name = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" class="${name}">${s}</text>`;

// axes for a height (cm) against a distance (km); returns the two scales and the markup
function frame(W, H, [x0, x1], [y0, y1], o = {}) {
  const L = o.left ?? 36, R = 6, T = o.top ?? 18, B = o.bottom ?? 34;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  let s = "";
  for (const v of o.yticks || [-20, 0, 20]) if (v >= y0 && v <= y1) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(L - 6, Y(v) + 4, num(v, o.digits || 0), "end");
  const span = x1 - x0, step = [50, 100, 200, 250, 500, 1000, 2000, 5000].find((k) => span / k <= Math.max(3, W / 95)) || 5000;
  for (let v = Math.ceil(x0 / step - 1e-9) * step; !o.xticks && v <= x1 + 1e-9; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + (X(v) < W - 12 ? text(X(v), H - B + 16, count(v)) : "");
  for (const [v, w] of o.xticks || []) s += text(X(v), H - B + 16, w);
  s += text((L + W) / 2, H - 2, o.x || "distance along the ring, km") + text(0, 11, o.y || "sea level, cm from the mean", "start");
  return { X, Y, s, L, R, T, B, back: (px) => x0 + ((px - L) / (W - L - R)) * (x1 - x0), up: (py) => y1 - ((py - T) / (H - T - B)) * (y1 - y0) };
}


const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const rules = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const upright = (f, H, x, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--${colour})" stroke-width="1.5" ${more}/>`;
const arrows = (svg, move) => { svg.setAttribute("tabindex", "0"); svg.addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); move(d); } }); };
// ---- what the figures of chapter 8 share: a curve read from its table, axes in powers of ten, and a map of pixels
const lg = Math.log10, pc = (v, d = 1) => `${num(100 * v, d)} %`;
const between = (xs, ys, x) => { if (x <= xs[0]) return ys[0]; let a = 0, b = xs.length - 1; if (x >= xs[b]) return ys[b]; while (b - a > 1) { const m = (a + b) >> 1; xs[m] <= x ? (a = m) : (b = m); } return ys[a] + ((ys[b] - ys[a]) * (x - xs[a])) / (xs[b] - xs[a]); };
const short = (v) => (v >= 1000 ? count(v) : v >= 100 ? num(v, 0) : v >= 1 ? num(v, 1).replace(/\.0$/, "") : num(v, 2 + (v < 0.1)).replace(/0+$/, ""));
const about = (v) => count(Number(v.toPrecision(3)));
const tens = (a, b) => range(a, b, 1).map((e) => [e, short(10 ** e)]);
const boxed = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const nearest = (xs, x) => xs.reduce((b, v, i) => (Math.abs(v - x) < Math.abs(xs[b] - x) ? i : b), 0);
const pick = (box, words, first, act) => choose(box, words.map((w, i) => [i, w]), first, act)();
// a map of pixels, rows from the bottom up; `shade(i)` gives a colour of the palette and its share, `point(i)` is told the pixel under the pointer
function pixelMap(parent, alt, columns, rows, shade, point) {
  const canvas = make("canvas", parent), k = 4; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.style.imageRendering = "pixelated"; canvas.style.cursor = "crosshair"; canvas.width = columns * k; canvas.height = rows * k; canvas.style.height = "auto"; canvas.style.aspectRatio = `${columns} / ${rows}`;
  const go = () => { const g = canvas.getContext("2d"); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, columns * k, rows * k); for (let i = 0; i < columns * rows; i++) { const [c, a] = shade(i); if (a < 0.004) continue; g.globalAlpha = clamp(a, 0, 1); g.fillStyle = ink(c); g.fillRect((i % columns) * k, (rows - 1 - Math.floor(i / columns)) * k, k, k); } };
  const on = (e) => { const b = canvas.getBoundingClientRect(), c = clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1), r = clamp(rows - 1 - Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1); point(r * columns + c); };
  canvas.style.touchAction = "pan-y"; canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on);
  new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return go;
}

// ---- what the maps of chapter 12 share: pixels of about 39 m, the first row on top, orange for gas and blue for less than none
const signed = (s, scale = 1) => Float32Array.from(unpack(s, Int16Array), (v) => v / scale);
function scene(parent, alt, rows, columns, value, full, marks, point) {
  const wrap = make("div", parent), k = 6; wrap.style.position = "relative"; const canvas = make("canvas", wrap); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = columns * k; canvas.height = rows * k;
  Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: `${columns} / ${rows}`, imageRendering: "pixelated", cursor: "crosshair", touchAction: "pan-y" });
  const go = () => { const g = canvas.getContext("2d"), top = full(); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, columns * k, rows * k); for (const [colour, sign] of [["f1", 1], ["f4", -1]]) { g.fillStyle = ink(colour); for (let i = 0; i < rows * columns; i++) { const a = (sign * value(i)) / top; if (a < 0.02) continue; g.globalAlpha = Math.min(a, 1); g.fillRect((i % columns) * k, Math.floor(i / columns) * k, k, k); } }
    g.globalAlpha = 1; g.strokeStyle = g.fillStyle = ink("ink"); g.lineWidth = 3; g.font = `600 ${5 * k}px system-ui, sans-serif`; g.textAlign = "center"; for (const m of marks()) { g.beginPath(); g.arc((m.column + 0.5) * k, (m.row + 0.5) * k, (m.size || 4) * k, 0, 7); g.stroke(); if (m.name) g.fillText(m.name, (m.column + 0.5) * k, (m.row - 5) * k); } };
  const on = (e) => { const b = canvas.getBoundingClientRect(); point(clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1), clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1)); };
  canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return go;
}

// ---- what the figures of chapter 13 share: curves with a pointer, rows with a likely range, and pictures of the ground
const opened = (m) => signed(m.values, m.scale);
const shown = (e) => e.map(([v, w]) => [lg(v), w ?? short(v)]);
// curves over one axis. o: x, log, ticks, xlab, ylab, y: [low, high], rows: [[value, words]], lines: () => [{y, colour, lo, hi, dash, dots}], tell: (i) => [...], first, more: (f, W, H) => svg
function curves(box, alt, o) {
  const X = o.log ? o.x.map(lg) : o.x, id = "c" + Math.random().toString(36).slice(2, 8); let i = o.first ?? 0, f; const pad = (X.at(-1) - X[0]) * 0.02;
  const p = plot(box, alt, (W) => { const H = o.height || 270; f = frame(W, H, [X[0] - pad, X.at(-1) + pad], o.y, { yticks: [], left: o.left || 44, xticks: o.log ? shown(o.ticks) : o.ticks, x: o.xlab, y: o.ylab }); const px = X.map(f.X);
    const one = (l) => { const at = X.map((_, k) => k).filter((k) => l.y[k] != null && isFinite(l.y[k])), xs = at.map((k) => px[k]), q = (v) => at.map((k) => f.Y(v[k])); return (l.lo ? fill(area(xs, q(l.lo), q(l.hi)), l.colour, 0.14) : "") + line(path(xs, q(l.y)), l.colour, l.width || 2.3, l.dash ? 'stroke-dasharray="5 4"' : "") + (l.dots ? at.map((k) => dot(px[k], f.Y(l.y[k]), l.colour, 3)).join("") : ""); };
    return [H, f.s + rules(f, W, o.rows) + upright(f, H, px[i], "muted") + boxed(id, f, W, H, o.lines().map(one).join("") + (o.more ? o.more(f, W, H) : ""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(i)); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go(); return go;
}
// a row for each method: the leak that it finds half of the time, and 8 of 10 tries of it
function rowsOf(box, alt, rows, o) {
  let i = o.first ?? 0, f; const high = 40, p = plot(box, alt, (W) => { const H = rows.length * high + 46; f = frame(W, H, o.x, [0, rows.length], { yticks: [], left: 8, top: 6, xticks: o.ticks, x: o.xlab, y: " " });
    return [H, f.s + o.ticks.map(([v]) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`).join("") + rows.map((r, k) => { const y = 6 + k * high + 28, none = r.half == null, c = r.colour || "f4"; return (k === i ? `<rect x="0" width="${W}" y="${y - 25}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y - 11, r.words, "start", "ink") + (none ? text(W - 8, y + 4, o.none || "", "end") : `<line x1="${f.X(r.likely[0])}" x2="${f.X(r.likely[1])}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="7" opacity="0.3" stroke-linecap="round"/>` + dot(f.X(r.half), y, c, 5)); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(rows[i], i)); }; p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, rows.length - 1); go(); };
  p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}
const leaks = (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": half of the leaks of ", [`${about(r.half)} kg/h`], ` are found. 8 of 10 redraws of the leaks give ${about(r.likely[0])} to ${about(r.likely[1])}.`];
// a picture with the first row on top; `tint(i)` is [red, green, blue]
function picture(parent, alt, rows, columns, tint, point) {
  const canvas = make("canvas", parent); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = columns; canvas.height = rows; Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: `${columns} / ${rows}`, imageRendering: "pixelated", cursor: "crosshair", touchAction: "pan-y" });
  const go = () => { const g = canvas.getContext("2d"), d = g.createImageData(columns, rows); for (let i = 0; i < rows * columns; i++) { const c = tint(i); d.data.set([c[0], c[1], c[2], 255], 4 * i); } g.putImageData(d, 0, 0); };
  const on = (e) => { const b = canvas.getBoundingClientRect(); point(clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1) * columns + clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1)); };
  canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] }); return go;
}
const grey = (v) => { const g = 30 + 2.1 * clamp(v, 0, 100); return [g, g, g]; };
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16)); };
// maps of readings with buttons between them, orange for gas and blue for less than none
function mapsOf(box, alt, maps, names, o) {
  const tools = make("div", box, "tools"), V = Object.fromEntries(names.map(([n]) => [n, opened(maps[n])])), { rows, columns } = maps[names[0][0]]; let w = names[0][0], hit = null;
  const go = scene(box, alt, rows, columns, (i) => V[w][i], () => o.full, () => o.marks || [], (r, c) => { hit = r * columns + c; tell(); }); key(box, [["f1", `gas, full colour at ${o.fullWords}`, "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { say(out, ...o.tell(w)); if (hit != null) out.append(" " + o.pixel(V[w][hit], hit)); };
  pick(tools, names.map(([, t]) => t), o.first || 0, (k) => { w = names[k][0]; go(); tell(); }); return go;
}
// one figure, several views of it: a button for each, drawn when it is first asked for
function views(box, words, first, draws) { const tools = make("div", box, "tools"), hosts = draws.map(() => null); pick(tools, words, first, (k) => { hosts.forEach((h) => h && (h.style.display = "none")); if (!hosts[k]) draws[k]((hosts[k] = make("div", box))); else { hosts[k].style.display = ""; window.dispatchEvent(new Event("resize")); } }); }
const shareRows = [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]);

// ---- what the figures of chapter 19 share: a picture of gas with lines drawn over it, and points with a pointer
const KM = 1000 / 39.2;   // pixels in a kilometre
const kgh = (v) => `${about(v)} kg/h`, kg = (v) => `${v < 10 ? num(v, 1) : about(v)} kg`, times = (v) => num(v, 2);
const bits = (s) => Uint8Array.from(s, (c) => +c);
// the outline of a mask, in pixels
const outline = (m, rows, columns, colour = "ink", w = 0.7) => { let d = ""; const on = (r, c) => r >= 0 && c >= 0 && r < rows && c < columns && m[r * columns + c]; for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) if (on(r, c)) { if (!on(r - 1, c)) d += `M${c},${r}h1`; if (!on(r + 1, c)) d += `M${c},${r + 1}h1`; if (!on(r, c - 1)) d += `M${c},${r}v1`; if (!on(r, c + 1)) d += `M${c + 1},${r}v1`; } return `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="square"/>`; };
const stroke = (x1, y1, x2, y2, colour = "ink", w = 1, more = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--${colour})" stroke-width="${w}" ${more}/>`;
const label = (x, y, s, anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="ink" style="font-size:5px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:1px">${s}</text>`;
const leak = (r, c) => `<circle cx="${c + 0.5}" cy="${r + 0.5}" r="2.4" fill="none" stroke="var(--ink)" stroke-width="0.9"/>`;
const ruler = (rows) => stroke(4, rows - 4, 4 + KM, rows - 4, "ink", 1.2) + label(4 + KM / 2, rows - 6, "1 km");
// a picture of readings, orange for gas and blue for less than none; `over()` is drawn on top, in pixels
function sheet(box, alt, rows, columns, value, full, over, point) {
  const host = make("div", box), go = scene(host, alt, rows, columns, value, () => full, () => [], point || (() => {})), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); host.lastChild.append(svg);
  svg.setAttribute("viewBox", `0 0 ${columns} ${rows}`); svg.setAttribute("aria-hidden", "true"); Object.assign(svg.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none", overflow: "hidden" });
  return () => { go(); svg.innerHTML = over(); };
}
// points over two axes. o: points [{x, y, colour}], logx, logy, x: [low, high], y, xticks [[v, words]], yticks, xlab, ylab, lines: () => [[xs, ys, colour, dash]], tell: (p) => [...], first
function dots(box, alt, o) {
  const a = o.logx ? lg : (v) => v, b = o.logy ? lg : (v) => v, id = "d" + Math.random().toString(36).slice(2, 8); let i = o.first || 0, f;
  const p = plot(box, alt, (W) => { const H = o.height || 290; f = frame(W, H, o.x.map(a), o.y.map(b), { yticks: [], left: 46, xticks: o.xticks.map(([v, w]) => [a(v), w]), x: o.xlab, y: o.ylab }); const P = o.points();
    return [H, f.s + rules(f, W, o.yticks.map(([v, w]) => [b(v), w])) + boxed(id, f, W, H, P.map((q) => `<circle cx="${f.X(a(q.x)).toFixed(1)}" cy="${f.Y(b(q.y)).toFixed(1)}" r="${o.r || 4}" fill="var(--${q.colour})" opacity="${o.opacity || 1}"/>`).join("") + o.lines().map(([xs, ys, c, dash]) => line(path(xs.map((v) => f.X(a(v))), ys.map((v) => f.Y(b(v)))), c, 2.3, dash ? 'stroke-dasharray="5 4"' : "")).join("") + dot(f.X(a(P[i].x)), f.Y(b(P[i].y)), "ink", 5) + (o.names ? P.map((q) => text(f.X(a(q.x)) + 8, f.Y(b(q.y)) + 4, q.name, "start", "ink")).join("") : ""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(o.points()[i], i)); };
  hover(p.svg, (x, y) => { const P = o.points(); let best = Infinity; P.forEach((q, k) => { const d = Math.hypot(f.X(a(q.x)) - x, f.Y(b(q.y)) - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, o.points().length - 1); go(); }); go(); return go;
}
// rows of a rate over the true one: 1 is right
const ratioRows = { x: [0, 4.2], ticks: [0, 1, 2, 3, 4].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "estimated leak over the true one" };
const ratio = (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": half of the answers are above ", [`${times(r.half)} times`], ` the true leak, and 8 of 10 lie between ${times(r.likely[0])} and ${times(r.likely[1])}.`];
const WORDS = { square: "square root of the area", longest: "longest way across", circle: "circle around the leak", lines: "lines across" }, INK = { square: "f4", longest: "f2", circle: "f1", lines: "f3" };

// ---- what the figures of chapter 20 share: the chain of puffs of `inversion.py`, clouds of answers, and a leak over its truth
const kgHour = 3600, turnOf = (t) => `${num(Math.abs(t), 1)}° to the ${t < 0 ? "left" : "right"}`;
const erf = (x) => { const t = 1 / (1 + 0.5 * Math.abs(x)), r = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? 1 - r : r - 1; };
const bell = (x) => (1 + erf(x / Math.SQRT2)) / 2;
// kg in a metre of way, the turn in degrees, the place of the leak and the width at 1 km in m, the power of its growth -> ppm m in each pixel
function chainOf(t, rows, columns, [R, C], rule) {
  const out = new Float32Array(rows * columns), c = Math.cos((t.turn * Math.PI) / 180), s = Math.sin((t.turn * Math.PI) / 180), m = rule.size, mass = (t.line * rule.every) / (m * m) / rule.unit;
  const share = (at, wide, n, zero) => { const v = new Float32Array(n); let a = bell((-zero * m - at) / wide); for (let i = 0; i < n; i++) { const b = bell(((i + 1 - zero) * m - at) / wide); v[i] = b - a; a = b; } return v; };
  for (let k = 0; k < rule.count; k++) { const way = (k + 0.5) * rule.every, wide = Math.hypot(rule.start, t.width * (way / 1000) ** t.growth), y = share(t.place[1] + s * way, wide, rows, R), x = share(t.place[0] + c * way, wide, columns, C); for (let i = 0; i < rows; i++) if (y[i] > 1e-7) for (let j = 0; j < columns; j++) out[i * columns + j] += mass * y[i] * x[j]; }
  return out.map((g) => between(rule.gas, rule.reads, g));
}
// a dashed line from the leak to where a chain goes, in pixels
const wayOf = (turn, [R, C], colour = "ink", far = 5.6) => stroke(C, R, C + far * KM * Math.cos((turn * Math.PI) / 180), R + far * KM * Math.sin((turn * Math.PI) / 180), colour, 0.9, 'stroke-dasharray="3 2"');
// a cloud of answers: wind across, leak up. sets: [{wind, rate, colour, words}], true: [wind, rate]
function cloud(box, alt, sets, true_, o = {}) {
  const top = o.top || Math.max(...sets.flatMap((s) => [...s.rate].sort((a, b) => a - b).slice(0, Math.floor(0.99 * s.rate.length)))) * 1.1, right = o.right || 7, step = [500, 1000, 2000, 5000, 10000, 20000].find((s) => top / s < 6), id = "q" + Math.random().toString(36).slice(2, 8);
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, right], [0, top], { yticks: [], left: 50, xticks: range(1, right - 1, 1).map((v) => [v, String(v)]), x: "wind at 10 m, m/s", y: "leak, kg/h" });
    return [H, f.s + rules(f, W, range(0, Math.floor(top / step) * step, step).map((v) => [v, count(v)])) + boxed(id, f, W, H, sets.map((s) => s.wind.map((u, i) => `<circle cx="${f.X(u).toFixed(1)}" cy="${f.Y(s.rate[i]).toFixed(1)}" r="2" fill="var(--${s.colour})" opacity="0.45"/>`).join("")).join("")) + upright(f, H, f.X(true_[0]), "muted") + dot(f.X(true_[0]), f.Y(true_[1]), "ink", 6)]; });
  return p;
}
const share8 = (q) => `8 of 10 between ${about(q[0])} and ${about(q[1])} kg/h`;
const overTruth = { x: [0.3, 1.9], ticks: [0.5, 1, 1.5].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "estimated leak over the true one" };
// how often bars hold the truth, for each share that they promise. sets: [{words, colour, held, dash}]
function promise(box, alt, levels, sets, first = 2) {
  curves(box, alt, { x: levels, first, ticks: levels.map((v) => [v, pc(v, 0)]), xlab: "what the bar promises", ylab: "how often it holds the true leak", y: [0, 1], rows: shareRows, lines: () => [{ y: levels, colour: "muted", dash: true }, ...sets.map((s) => ({ y: s.held, colour: s.colour, dots: true, dash: s.dash }))], keys: [["muted", "a bar that keeps its promise (dashed)"], ...sets.map((s) => [s.colour, s.words])], tell: (i) => [`A bar that promises ${pc(levels[i], 0)} holds the true leak in `, ...sets.flatMap((s, j) => [j ? ", " : "", [pc(s.held[i], 0)], ` (${s.words})`]), " of the pictures."] });
}
// the value that a share q of some numbers lie below
const sorted = (v) => [...v].sort((a, b) => a - b), part = (v, q) => { const s = sorted(v); return s[Math.round(q * (s.length - 1))]; };

// ---- tutorial 21.3: two satellites that are both a little wrong
const D = DATA, { rows, columns } = D.picture, phi2 = (k) => 2 * bell(k) - 1, FAR = 1.96, share = (v, d = 0) => pc(v, d);

// ---- mornings
function mornings(box, alt) {
  const M = D.mornings, n = M.said[0].length, q = D.rate; let i = 9, way = "noise", f; const tools = make("div", box, "tools"), high = 11;
  const holds = (k) => Math.abs(M[way][0][k] - q) < FAR * M[way][1][k];
  const p = plot(box, alt, (W) => { const H = n * high + 52; f = frame(W, H, [0.68, 1.32], [0, n], { yticks: [], left: 8, top: 8, xticks: [0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3].map((v) => [v, v === 1 ? "true" : num(v, 1)]), x: "leak over the true one", y: " " }); const y = (k) => 8 + (k + 0.5) * high;
    return [H, f.s + `<rect x="0" width="${W}" y="${y(i) - high / 2}" height="${high}" fill="var(--panel)"/>` + `<line x1="${f.X(1)}" x2="${f.X(1)}" y1="8" y2="${8 + n * high}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + range(0, n - 1, 1).map((k) => { const m = M[way][0][k] / q, b = (FAR * M[way][1][k]) / q, c = holds(k) ? "f3" : "f1"; return `<line x1="${f.X(Math.max(m - b, 0.68))}" x2="${f.X(Math.min(m + b, 1.32))}" y1="${y(k)}" y2="${y(k)}" stroke="var(--${c})" stroke-width="5" opacity="0.45" stroke-linecap="round"/>` + dot(f.X(m), y(k), c, 3) + M.said.map((s, j) => `<path d="M${f.X(s[k] / q)},${y(k) - 4}v8" stroke="var(--${j ? "f2" : "f4"})" stroke-width="2"/>`).join(""); }).join("")]; });
  key(box, [["f4", "satellite A says"], ["f2", "satellite B says"], ["f3", "the two together, bar holds the truth", "dot"], ["f1", "bar misses the truth", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const hit = range(0, n - 1, 1).filter(holds).length; say(out, `The bar holds the true leak on `, [`${hit} of ${n} pairs`], `. Over many: ${share(D.ways[way].holds)}, and it promises 95 %. Here A says ${about(M.said[0][i])} and B ${about(M.said[1][i])} kg/h, together ${about(M[way][0][i])} ± ${about(FAR * M[way][1][i])}.`); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 8) / high), 0, n - 1); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, n - 1); go(); });
  pick(tools, ["only noise", "noise and offsets"], 0, (k) => { way = ["noise", "offset"][k]; go(); });
}

// ---- promise
function promised(box, alt) {
  const tools = make("div", box, "tools"), b = slider(tools, "Hidden offset", 0, 0.3, 0.01, D.offset, (v) => share(v)), s = slider(tools, "Noise", 0.01, 0.2, 0.01, D.noise, (v) => share(v)), N = range(1, 10, 1);
  const real = (n) => Math.hypot(s.value, b.value) / Math.sqrt(n), says = (n) => s.value / Math.sqrt(n), held = () => phi2((FAR * says(1)) / real(1));
  curves(box, alt, { x: N, first: 1, ticks: [1, 2, 4, 6, 8, 10].map((v) => [v, String(v)]), xlab: "satellites, each with an offset of its own", ylab: "error of the mean, as a share of the leak", y: [0, 0.37], rows: [0, 0.1, 0.2, 0.3].map((v) => [v, share(v)]), lines: () => [{ y: N.map(says), colour: "f1", dots: true }, { y: N.map(real), colour: "f3", dots: true }], keys: [["f1", "what the bar says"], ["f3", "how far off it is"]], tell: (i) => [`With ${N[i]} satellite${i ? "s" : ""}: the bar says ${share(says(N[i]), 1)}, the error is ${share(real(N[i]), 1)}. A 95 % bar holds the truth `, [`${share(held())} of the time`], "."] });
  const again = () => { b.put(); s.put(); box.querySelector("svg").dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft" })); box.querySelector("svg").dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" })); }; b.input.oninput = s.input.oninput = again;
}

// ---- learned
function learned(box, alt) {
  const L = D.learned, x = L.map((l) => l.count);
  curves(box, alt, { x, log: true, first: 3, ticks: x.map((v) => [v, String(v)]), xlab: "leaks that both satellites have seen", ylab: "how well we know it, share of a leak", y: [0, 0.11], rows: [0, 0.05, 0.1].map((v) => [v, share(v)]), lines: () => [{ y: L.map((l) => l.mean), colour: "f1", dots: true }, { y: L.map((l) => l.difference), colour: "f3", dots: true }], keys: [["f1", "what both have in common"], ["f3", "the difference between the two"]], tell: (i) => [`After ${x[i]} shared leak${i ? "s" : ""} we know the difference of the two offsets to `, [share(L[i].difference, 1)], ` and their mean to ${share(L[i].mean, 1)}.`] });
}

// ---- more
function more(box, alt) {
  const tools = make("div", box, "tools"), w = slider(tools, "Error that all pictures share", 0, 0.3, 0.05, 0, (v) => share(v)), N = range(1, 30, 1), one = (n, sats) => Math.sqrt(D.noise ** 2 / n + D.offset ** 2 / sats + w.value ** 2), K = [[(n) => one(n, 1), "one satellite, again and again", "f1"], [(n) => one(n, Math.min(n, 2)), "two satellites in turn", "f2"], [(n) => one(n, n), "a new satellite each time", "f3"]];
  curves(box, alt, { x: N, first: 9, ticks: [1, 5, 10, 15, 20, 25, 30].map((v) => [v, String(v)]), xlab: "pictures", ylab: "error of the mean", y: [0, 0.33], rows: [0, 0.1, 0.2, 0.3].map((v) => [v, share(v)]), lines: () => K.map(([get, , colour]) => ({ y: N.map(get), colour })), keys: K.map(([, words, colour]) => [colour, words]), tell: (i) => [`With ${N[i]} picture${i ? "s" : ""}: `, ...K.flatMap(([get, words], k) => [k ? ", " : "", [share(get(N[i]), 1)], ` (${words})`]), "."] });
  w.input.oninput = () => { w.put(); const s = box.querySelector("svg"); s.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft" })); s.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" })); };
}

// ---- wait
function wait(box, alt) {
  const W = D.waits, x = W.minutes, C3 = ["f4", "f2", "f3"], words = W.of.map((o) => `the first ${o.far / 1000} km count`), line_ = (k) => W.of.map((o, j) => ({ y: o[k], colour: C3[j] })), ticks = [0, 5, 10, 15, 20].map((v) => [v, String(v)]), keys = words.map((w, j) => [C3[j], w]);
  views(box, ["error that comes back", "error of two pictures"], 0, [(h) => curves(h, alt, { x, first: 4, ticks, xlab: "minutes between two pictures", ylab: "share of the error that comes back", y: [-0.45, 1.05], rows: [0, 0.5, 1].map((v) => [v, num(v, 1)]), lines: () => line_("again"), keys, tell: (i) => [`After ${x[i]} minutes: `, ...W.of.flatMap((o, j) => [j ? ", " : "", [num(o.again[i], 2)], ` (${o.far / 1000} km)`]), ". 1 is the same error again, 0 a new one."] }), (h) => curves(h, alt, { x, first: 4, ticks, xlab: "minutes between two pictures", ylab: "error of the mean of both", y: [0, 0.2], rows: [0, 0.05, 0.1, 0.15, 0.2].map((v) => [v, share(v)]), lines: () => line_("two"), keys, tell: (i) => [`Two pictures ${x[i]} minutes apart: off by `, ...W.of.flatMap((o, j) => [j ? ", " : "", [share(o.two[i])], ` (${o.far / 1000} km)`]), "."] })]);
}

// ---- cloud
const DOES = [["ignored", "use all pixels"], ["widened", "flagged pixels: 10 × the variance"], ["dropped", "leave flagged pixels out"], ["missed", "left out, a fifth of the cloud unflagged"]];
function cloud_(box, alt) {
  const V = opened(D.picture), F = D.flags.flat(); sheet(make("div", box), alt, rows, columns, (i) => V[i], 600, () => outline(F, rows, columns, "ink", 0.4) + `<text x="${columns - 2}" y="3.6" text-anchor="end" class="ink" style="font-size:2.9px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.6px">satellite B, and its cloud</text>`)();
  key(box, [["f1", "gas, full colour at 600 mg/m²", "dot"], ["f4", "less than none", "dot"]]); const row = (w, who) => DOES.map(([k, words], j) => { const o = D.clouds[k][who]; return { half: o.rate / D.rate, likely: [(o.rate - FAR * o.bar) / D.rate, (o.rate + FAR * o.bar) / D.rate], words, colour: ["f1", "f2", "f3", "f4"][j], rate: o.rate, bar: o.bar }; });
  views(box, ["B alone", "A and B"], 0, ["B", "both"].map((who) => (h) => rowsOf(h, "The leak that comes out, for four ways to treat the cloud", row(0, who), { x: [0.55, 1.15], ticks: [0.6, 0.8, 1].map((v) => [v, v === 1 ? "1 = true" : num(v, 1)]), xlab: "estimated leak over the true one", first: 0, tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [kgh(r.rate)], ` ± ${about(FAR * r.bar)} (true: ${about(D.rate)}).`] })));
}

const FIGURES = { mornings, promise: promised, learned, more, wait, cloud: cloud_ };

export default {
  async render({ model, el }) {
    if (!document.getElementById("gp-colours")) document.head.append(Object.assign(document.createElement("style"), { id: "gp-colours", textContent: COLOURS }));
    const style = el.querySelector("link");   // the plots measure themselves, so wait for their styles
    if (style && !style.sheet) await new Promise((go) => { style.onload = style.onerror = go; });
    const box = make("div", el, "fig"), alt = model.get("alt") || "";
    box.setAttribute("role", "group"); box.setAttribute("aria-label", alt);
    box.style.minHeight = "22rem";   // hold the place until the figure is drawn
    new IntersectionObserver((list, me) => { if (list.some((e) => e.isIntersecting)) { me.disconnect(); box.style.minHeight = ""; FIGURES[model.get("figure")](box, alt, model.get("solved")); } }, { rootMargin: "900px" }).observe(box);
  },
};
