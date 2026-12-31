# Changelog
all tests are using UHO_Lichess_4852_v1.epd book

format : 
```
(TC, threads, hash)
elo
nElo
pentanomial
nElo bounds (passed or failed)
```

## unreleased
<table>
<tr>
<td> change </td> <td> faster </td> <td> STC </td> <td> LTC </td> <td> slower </td>
</tr>
<tr>
<td> fractional depth </td>
<td> not need to be tested </td>
<td>

```
(10+0.1, 1t, 16MB):
2.74 +/- 2.20
4.87 +/- 3.92
[236, 3616, 7237, 3668, 329]
[0.00, 5.00] (passed)
```

</td>
<td>

```
(60+0.6, 1t, 128MB):
4.98 +/- 3.49
9.89 +/- 6.94
[17, 1065, 2534, 1163, 37]
[0.00, 5.00] (passed)
```

</td>
<td> no need to be tested </td>
</tr>
<tr>
<td>640 L1 net</td>
<td>

```
(20000 nodes, 1t, 16MB):
18.59 +/- 8.67
26.92 +/- 12.52
[69, 317, 588, 395, 109]
[0.00, 5.00] (passed)
```

</td>
<td> 

```
(10+0.1, 1t, 16MB):
-4.49 +/- 4.73
-7.75 +/- 8.16
[90, 877, 1615, 831, 68]
[0.00, 5.00] (failed)
```
</td> <td> not tested </td>
<td>

```
(20+0.2, 8t, 1024MB):
15.43 +/- 6.84
30.10 +/- 13.32
[8, 252, 677, 356, 14]
[0.00, 5.00] (passed)
```

</td>
</tr>
<tr>
<td> 16 input buckets </td>
<td>

```
(20000 nodes, 1t, 16MB):
10.96 +/- 6.43
15.91 +/- 9.33
[133, 606, 1065, 680, 180]
[0.00, 5.00] (passed)
```

</td>

<td>

```
(10+0.1, 1t, 16MB):
7.80 +/- 4.92
13.16 +/- 8.30
[75, 778, 1537, 867, 106]
[0.00, 5.00] (passed)
```

</td>
<td> 

```
(60+0.6, 1t, 128MB):
15.21 +/- 6.88
29.02 +/- 13.11
[6, 279, 674, 371, 19]
[0.00, 5.00] (passed)
```

</td> <td> no need to be tested </td>
</tr>
<tr>
<td> merged king planes (same bench, reduce binary size) </td>
<td>

```
(4+0.04, 1t, 16MB):
-0.57 +/- 1.85
-0.98 +/- 3.15
[643, 5516, 11092, 5421, 652]
[-5.00, 0.00] (passed)
```
</td>
<td> no need to be tested </td> <td> no need to be tested </td> <td> no need to be tested </td>
</tr>
<tr>
<td>complexity tm</td>
<td>no need to be tested</td>
<td>

```
(10+0.1, 1t, 16MB):
3.87 +/- 2.97
7.18 +/- 5.51
[100, 1694, 3911, 1790, 137]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
3.44 +/- 2.65
7.09 +/- 5.45
[19, 1685, 4265, 1822, 28]
[0.00, 5.00] (passed)
```
</td><td> no need to be tested </td>
</tr>
<tr>
<td>index mainhist by threat</td> <td> no need to be tested </td>
<td>

```
(10+0.1, 1t, 16MB):
14.47 +/- 6.76
26.99 +/- 12.58
[16, 290, 742, 390, 27]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
15.76 +/- 6.80
32.11 +/- 13.83
[1, 233, 640, 333, 6]
[0.00, 5.00] (passed)
```
</td><td> no need to be tested </td>
</tr>
<tr>
<td>razoring</td> <td> no need to be tested</td>
<td>

```
(10+0.1, 1t, 16MB):
9.98 +/- 5.53
18.35 +/- 10.16
[27, 476, 1130, 567, 46]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
6.62 +/- 4.15
13.46 +/- 8.44
[8, 691, 1738, 807, 12]
[0.00, 5.00] (passed)
```
</td>
<td> no need to be tested</td>
</tr>
<tr>
<td>be consistent with bullet for output bucket id </td>
<td>no need to be tetsed </td>
<td>

```
(10+0.1, 1t, 16MB):
6.99 +/- 4.45
nElo: 12.91 +/- 8.22
[42, 768, 1674, 900, 45]
[0.00, 5.00] (passed)
```
</td>
<td>no need to be tetsed </td><td>no need to be tetsed </td>
</tr>
<tr>
<td>update corrhist for fail low</td>
<td>no need to be tested</td>
<td>

```
(10+0.1, 1t, 16MB):
7.55 +/- 4.67
13.81 +/- 8.54
[45, 696, 1563, 822, 51]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
13.85 +/- 6.30
28.66 +/- 13.02
[2, 257, 745, 358, 6]
[0.00, 5.00] (passed)
```
</td>
<td>no need to be tested</td>
</tr>
<tr>
<td>shared corrhist</td>
<td>no need to be tested</td>
<td>no need to be tested</td>
<td>no need to be tested</td>
<td>

```
(10+0.1, 8t, 128MB):
11.86 +/- 5.80
24.32 +/- 11.89
[4, 321, 880, 431, 5]
[0.00, 5.00] (passed)
```
</td>
</tr>
<tr>
<td>pp net</td>
<td>

```
(20000 nodes, 1t, 16MB):
11.20 +/- 6.39
17.00 +/- 9.69
[108, 532, 1060, 627, 140]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(10+0.1, 1t, 16MB):
5.10 +/- 3.64
9.35 +/- 6.67
[81, 1147, 2603, 1290, 86]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
6.93 +/- 4.29
13.84 +/- 8.56
[8, 693, 1639, 807, 14]
[0.00, 5.00] (passed)
```
</td>
<td>no need to be tested</td>
</tr>
<tr>
<td>dual act</td>
<td>

```
(20000 nodes, 1t, 16MB):
18.11 +/- 8.33
28.11 +/- 12.91
[38, 311, 598, 358, 87]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(10+0.1, 1t, 16MB):
7.73 +/- 4.74
14.26 +/- 8.74
[37, 667, 1504, 778, 49]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
15.75 +/- 6.86
31.22 +/- 13.58
[3, 255, 629, 367, 4]
[0.00, 5.00] (passed)
```
</td>
<td>no need to be tested</td>
</tr>
<tr>
<td>keep the tt move on fail low</td>
<td>no need to be tested</td>
<td>

```
(10+0.1, 1t, 16MB):
2.55 +/- 2.05
4.85 +/- 3.90
[130, 3561, 7667, 3713, 166]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
7.05 +/- 4.29
14.43 +/- 8.78
[3, 646, 1588, 766, 4]
[0.00, 5.00] (passed)
```
</td>
<td>no need to be tested</td>
</tr>
<tr>
<td>50mr scaling</td>
<td>no need to be tested</td>
<td>

```
(10+0.1, 1t, 16MB):
(book=fortresses_torch.epd)
13.89 +/- 5.58
37.49 +/- 15.03
[0, 102, 741, 182, 1]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
0.92 +/- 2.60
1.88 +/- 5.33
[11, 1880, 4335, 1927, 9]
[-5.00, 0.00]
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
(book=fortresses_torch.epd)
10.95 +/- 4.67
32.73 +/- 13.96
[0, 98, 919, 173, 0]
[0.00, 5.00]
```
</td>
</tr>
<tr>
<td>aperire net</td>
<td>no need to be tested</td>
<td>

```
(10+0.1, 1t, 16MB):
27.93 +/- 9.99
46.97 +/- 16.72
[18, 153, 365, 264, 29]
[0.00, 5.00] (passed)
```
</td>
<td>

```
(60+0.6, 1t, 128MB):
10.25 +/- 5.03
19.40 +/- 9.52
[22, 549, 1273, 688, 28]
[0.00, 5.00] (passed)
```
</td>
<td>no need to be tested</td>
</tr>
</table>
