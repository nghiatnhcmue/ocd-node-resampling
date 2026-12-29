# Tổng hợp gói 1 đến 7

Số lấy từ `G1.md`, `G2.md`, `G3.md`, `G4.md`, `G5.md`, `G6.md`, `G7.md` và `summary.json`. Kế hoạch viết trước khi chạy: `PLAN_G1.md` đến `PLAN_G7.md`. Cả bảy gói đã chạy xong và được tính lại độc lập. FN là null CCM toàn phần, NR là rút lại theo phần, FT-1.3 là ngưỡng cố định.

## Kết luận ngắn

1. **DOT-CCM trên fresh3:** Pha I + NR hơn bản đầy đủ (Pha I + II) ở cả bốn độ đo, nhưng mức hơn nhỏ (ONMI +0,0055) và tốn khoảng 8 lần thời gian.
2. **FN và NR ở cùng α, B, sàn:** NR không hơn FN ở mọi thuật toán. NR hơn chắc chắn với DANMF, kém nhẹ với ClusterONE và BigCLAM. Với OSLOM, Infomap, SLPA, kết luận phụ thuộc cách xử lý lượt rỗng.
   Lấy trung bình 6 thuật toán thì không ô FN nào nằm trên biên Pareto; NR và FT-1.3 thì có.
3. **Che mức thuộc:** NR khôi phục khoảng 28% mức bị che với precision 0,79 đến 0,88. NR không hơn FN, và kém FT-1.3 một chút, khi phủ nền là nhãn thật.
   Trên phủ của thuật toán, NR thường hơn FT-1.3; so với FN thì lại phụ thuộc cách xử lý lượt rỗng.
4. **Điểm yếu chung:** ở ô (µt; µw) = (0,2; 0,4), mọi bước thêm đều làm giảm ONMI của DOT-CCM, FDP khoảng 0,8.
5. **Cổng thích nghi (gói 7)** sửa được điểm yếu đó cho OSLOM, SLPA, BigCLAM trên dữ liệu giữ riêng, không đổi gì ở các ô khác; nó không giúp ClusterONE, Infomap và gần như không giúp DANMF.
6. **PPI có trọng số (gói 4):** NR giữ được FAR trên mạng thật (trung bình không quá 0,031), nhưng chỉ tăng ONMI rõ ở SLPA và DANMF, và không hơn FT-1.3. Cổng không mở lần nào nên chưa được thử trên mạng thật.
7. **Độ nhạy (gói 5):** kết quả của NR gần như không phụ thuộc các chi tiết của EM và sàn t₀ từ 0,3 đến 0,7 (trừ Infomap, ClusterONE giảm nhẹ ở 0,7). Rút lại 10% hay 20% đỉnh mỗi lượt cho ONMI lệch nhau không quá 0,004.
   Tỉ lệ lớn hơn làm hại Infomap, DANMF và có đồ thị null vượt FAR 0,05 khá xa. Phần có ích thật sự là tỉ phần: bỏ đi thì FDP tăng ở cả sáu thuật toán.
8. **Mạng lớn (gói 6):** NR giữ FAR dưới 0,05 ở N = 5.000 và 10.000, trong khi FN của bài vượt ở 5/18 tổ hợp. NR vẫn tăng ONMI ở 5/6 thuật toán, nhưng FT-1.3 gần như bằng NR (kém không quá 0,008) mà không phải chạy lại.
9. **Thời gian song song đo thật** dài hơn ước tính của bài 16 đến 30% (trung vị theo bộ mạng); 5 nhân tăng tốc 2,0 đến 2,6 lần chứ không phải 2,8 đến 3,3 lần.

## Gói 1: DOT-CCM trên 100 mạng fresh3

| cấu hình | ONMI | Omega | ONF1 | FDP bước cuối | FAR lớn nhất trong ba loại null | giây (1 luồng) |
|---|---|---|---|---|---|---|
| Pha I | 0,6977 | 0,7091 | 0,3990 | - | - | 108 |
| Pha I + II (đầy đủ) | 0,7173 | 0,7268 | 0,5470 | 0,335 | 0,006 | 115 |
| Pha I + NR | 0,7228 | 0,7322 | 0,5732 | 0,259 | 0,023 | 893 |
| Pha I + II + NR | 0,7260 | 0,7350 | 0,5987 | 0,306 | 0,026 | 933 |

FAR là tỉ lệ đỉnh null được thêm mức thuộc so với Pha I, trung bình theo đồ thị, lấy loại null cao nhất.

- **Pha I + NR so với bản đầy đủ:** ONMI +0,0055, Omega +0,0053, ONF1 +0,0262, đều có ý nghĩa sau BH. Đổi lại, FAR cao hơn (0,023 so với 0,006) và chạy lâu hơn gần 8 lần.
- **Cả hai bước thêm:** trung bình cao nhất, nhưng kế hoạch không có phép kiểm định giữa cấu hình này và Pha I + NR, nên không kết luận cái nào hơn.
- **So với 6 thuật toán:** bản đầy đủ hơn cả 6 phủ gốc về ONMI và Omega; Pha I + NR hơn cả 6 thuật toán + NR về ONMI và Omega. Với OSLOM khoảng cách nhỏ: ONMI hơn khoảng 0,02;
  Omega có ý nghĩa theo Wilcoxon nhưng CI của hiệu trung bình chứa 0.
- **ONF1 thì không dẫn đầu:** Pha I + NR kém SLPA + NR (−0,046) và không khác ClusterONE + NR, BigCLAM + NR.
- **Chỗ hỏng:** ở ô (0,2; 0,4), ONMI giảm từ 0,746 xuống 0,710 (Pha II) và 0,721 (NR); FDP 0,85 và 0,82. Xem `fig/g1_theo_o.png`.
- **Phần rỗng:** khi chạy lại trên phần rút lại, Pha I có lúc không cho cộng đồng nào cỡ được xét (2 đến n/2 đỉnh): 3/500 phần ở mạng gốc, 67/310 phần ở đồ thị null. NR bỏ các phần này.

## Gói 2: FN và NR ở cùng điều kiện

Ô chính: α = 0,02, B = 5, sàn 0,5. `bỏ`: bỏ lượt rỗng; `tính`: lượt rỗng tính là không vượt ngưỡng. Kế hoạch chỉ cho kết luận khi hai cách đồng ý.

ONMI / FAR lớn nhất trong ba loại null:

| thuật toán | FN, bỏ | FN, tính | NR, bỏ | NR, tính | FT-1.3 | ONMI: NR so với FN |
|---|---|---|---|---|---|---|
| OSLOM | 0,6964 / 0,007 | 0,7059 / 0,123 | 0,7042 / 0,031 | 0,7042 / 0,033 | 0,7012 / 0,009 | không kết luận |
| ClusterONE | 0,5747 / 0,034 | 0,5747 / 0,034 | 0,5700 / 0,027 | 0,5700 / 0,027 | 0,5576 / 0,002 | NR kém |
| Infomap | 0,4635 / 0,004 | 0,5121 / 0,020 | 0,5062 / 0,011 | 0,5113 / 0,016 | 0,4839 / 0,001 | không kết luận |
| SLPA | 0,5681 / 0,024 | 0,5693 / 0,055 | 0,5688 / 0,021 | 0,5694 / 0,049 | 0,5689 / 0,016 | không kết luận |
| BigCLAM | 0,6078 / 0,032 | 0,6078 / 0,032 | 0,6058 / 0,024 | 0,6058 / 0,024 | 0,6005 / 0,006 | NR kém |
| DANMF | 0,4031 / 0,019 | 0,4031 / 0,019 | 0,4250 / 0,020 | 0,4250 / 0,020 | 0,4289 / 0,031 | NR hơn |

- **Vì sao phụ thuộc lượt rỗng:** trên 100 mạng gốc, null toàn phần không cho cộng đồng nào cỡ được xét (2 đến n/2 đỉnh) ở 498/500 lượt của OSLOM, 493/500 của Infomap và 260/500 của SLPA. Với OSLOM và Infomap,
  bỏ các lượt đó thì FN gần như không thêm gì, còn tính chúng thì ngưỡng về sàn. NR gặp ít hơn: 0, 86 và 29 trên 500.
- **OSLOM:** nếu tính lượt rỗng, FN có ONMI ngang NR (0,7059 so với 0,7042) nhưng FAR là 0,123, còn NR 0,033. Đổi α không giúp được FN: FAR vẫn 0,12 ở mọi α và B.
- **ClusterONE và BigCLAM:** FN hơn NR 0,005 và 0,002 về ONMI. Với ClusterONE, ngưỡng FN luôn nằm ở sàn nên FAR là 0,034 ở mọi α, còn NR đổi được FAR theo α. Với BigCLAM, FN vẫn nhỉnh hơn khi so ở cùng FAR thực đo
  (0,6057 so với 0,6046 ở FAR 0,02).
- **DANMF:** NR hơn 0,022 về ONMI, và vẫn hơn ở cùng FAR thực đo (0,4246 so với 0,4049 ở FAR 0,02).
- **Tăng B từ 5 lên 20 hầu như không đổi gì** ở cả hai cách (`G2.md`, bảng ONMI / FAR / FDP).
- **Trung bình 6 thuật toán** (α = 0,02; B = 5): NR có ONMI 0,563 đến 0,564, FAR 0,023 đến 0,028; FN có ONMI 0,552 đến 0,562, FAR 0,020 đến 0,047; FT-1.3 có ONMI 0,557, FAR 0,011. Không ô FN nào trên biên,
  dù tính cả bốn mục tiêu, bỏ thời gian, hay chỉ xét ONMI và FAR, ở cả hai cách xử lý lượt rỗng.
- **FT-1.3 là đối thủ thật:** không phải chạy lại lần nào. NR hơn FT-1.3 về ONMI ở OSLOM, ClusterONE, Infomap, BigCLAM (+0,003 đến +0,022), ngang ở SLPA, kém ở DANMF (−0,004). Các hiệu này tính thêm sau, không nằm trong kế hoạch.

Hình: `fig/g2_onmi_far.png`.

## Gói 3: khôi phục mức thuộc bị che

Phủ nền là nhãn thật, che đều, precision / recall / F1:

| cách | che 10% | che 30% | che 50% | mức sai ở đỉnh không bị che, che 30% |
|---|---|---|---|---|
| NR | 0,79 / 0,29 / 0,41 | 0,86 / 0,28 / 0,40 | 0,88 / 0,28 / 0,40 | 4 |
| FN | 0,79 / 0,30 / 0,41 | 0,86 / 0,28 / 0,41 | 0,88 / 0,28 / 0,41 | 4 |
| FT-1.3 | 0,78 / 0,30 / 0,42 | 0,86 / 0,30 / 0,42 | 0,88 / 0,30 / 0,42 | 5 |
| p thô (RAWP) | 0,65 / 0,31 / 0,40 | 0,78 / 0,29 / 0,41 | 0,83 / 0,29 / 0,41 | 13 |
| LFM | 0,17 / 0,75 / 0,25 | 0,32 / 0,71 / 0,41 | 0,42 / 0,66 / 0,49 | 525 |
| CAS+ | 0,09 / 0,95 / 0,16 | 0,24 / 0,92 / 0,38 | 0,37 / 0,89 / 0,52 | 561 |

- **NR thận trọng:** ít thêm sai nhưng bỏ sót khoảng 70% mức bị che. Khi che 50%, CAS+ và LFM có F1 chung cao hơn NR (0,52 và 0,49 so với 0,40).
- **Nút thắt chủ yếu là ngưỡng, không phải xếp hạng:** nếu biết trước mỗi đỉnh thiếu mấy mức, cùng điểm số đó tìm đúng 71 đến 74%. Tỉ lệ strength đơn thuần còn xếp hạng nhỉnh hơn (75 đến 76%).
- **Đỉnh mất hết cộng đồng:** cách rất đơn giản TOP1 (vào cộng đồng nhận tỉ lệ strength lớn nhất) có F1 0,52 so với 0,42 của NR, precision 0,88. Đây là chỗ NR có thể cải thiện.
- **Đỉnh còn cộng đồng khác:** NR, FN, FT-1.3 gần như nhau (F1 0,39 đến 0,43).
- LFM và CAS+ có F1 cao ở hai tầng riêng (0,65 đến 0,86) vì hai tầng đó không tính các mức sai ở đỉnh không bị che.

Phủ nền là phủ của thuật toán, che 30%. Ô bảng: F1 chung / số mức sai trung bình ở đỉnh không bị che:

| thuật toán | FN, bỏ | FN, tính | NR, bỏ | NR, tính | FT-1.3 | TOP1 |
|---|---|---|---|---|---|---|
| OSLOM | 0,01 / 1 | 0,66 / 52 | 0,63 / 12 | 0,63 / 12 | 0,57 / 6 | 0,46 / 0 |
| ClusterONE | 0,78 / 6 | 0,78 / 6 | 0,77 / 4 | 0,77 / 4 | 0,61 / 0 | 0,45 / 10 |
| Infomap | 0,03 / 0 | 0,73 / 22 | 0,64 / 14 | 0,74 / 20 | 0,66 / 3 | 0,85 / 0 |
| SLPA | 0,38 / 9 | 0,46 / 23 | 0,44 / 11 | 0,44 / 12 | 0,42 / 9 | 0,26 / 0 |
| BigCLAM | 0,60 / 21 | 0,60 / 21 | 0,59 / 17 | 0,59 / 17 | 0,52 / 8 | 0,24 / 12 |
| DANMF | 0,48 / 18 | 0,48 / 18 | 0,48 / 27 | 0,48 / 27 | 0,47 / 28 | 0,17 / 142 |

- **FN và NR:** với OSLOM và Infomap, nếu bỏ lượt rỗng thì FN gần như không khôi phục được gì (F1 0,01 và 0,03). Nếu tính lượt rỗng thì ngược lại: với OSLOM, FN có F1 cao hơn NR khi che từ 30% trở lên
  (0,66 so với 0,63 ở mức 30%), nhưng số mức sai ở đỉnh không bị che gấp khoảng 4 lần (52 so với 12). NR gần như không đổi giữa hai cách, trừ Infomap (0,64 và 0,74).
- **Khi hai cách đồng ý:** chỉ Infomap cho NR hơn FN ở mọi tỉ lệ che, và khi tính lượt rỗng thì mức hơn rất nhỏ (0,003 đến 0,011). Với ClusterONE và BigCLAM, FN nhỉnh hơn khi che từ 30% (0,006 đến 0,018). Với DANMF, FN hơn ở mức 10% và NR hơn ở mức 50%.
- **NR so với FT-1.3** (bỏ lượt rỗng): NR hơn rõ ở OSLOM, ClusterONE, SLPA, BigCLAM (0,01 đến 0,17), ngang ở DANMF, không rõ chiều ở Infomap.
- **Infomap:** TOP1 tốt hơn hẳn mọi cách khác, vì Infomap chia đồ thị thành các cộng đồng rời nhau nên đỉnh bị che luôn mất hết cộng đồng.

Hình: `fig/g3_f1_nhan_that.png`, `fig/g3_f1_thuat_toan.png`.

## Kiểm tra

- **Số việc:** gói 1 có 162/162 đồ thị và 10/10 mạng đo thời gian; gói 2 có 972/972; gói 3 có 80/80 nhãn thật, 480/480 phủ thuật toán, 240/240 phần bổ sung.
- **Tính lại từ tệp thô bằng mã riêng** (`experiments/q1_check.py`): ngưỡng, tập thêm, ONMI, FAR, số thêm sai, F1, recall đều khớp. Wilcoxon và BH của các phép chính cũng được tính lại và khớp.
- **Ngưỡng cũ của E34:** tái tạo đúng 972/972 cho cả FN và NR.

## Chỗ khác với kế hoạch

- **Sửa sau khi chạy, gói 3:** Infomap trả về đúng một cộng đồng gồm cả đồ thị ở hai mạng, làm hai việc dừng vì lỗi. Đã sửa để trường hợp này là "không thêm gì" và chạy lại hai việc đó.
- **Bổ sung sau khi xem gói 2:** FN và NR với lượt rỗng `count` trên phủ của OSLOM, Infomap, SLPA. Kế hoạch gói 3 chỉ có `drop`.
- **Nhãn kết luận:** khi Wilcoxon có ý nghĩa nhưng chiều theo thứ hạng ngược với dấu của hiệu trung bình, bảng ghi "trái chiều" thay vì "hơn" hay "kém".
- **Gói 6, DOT-CCM song song:** 4 lượt 5 nhân (3 ở N = 5.000, 1 ở N = 10.000) dừng vì hết bộ nhớ. Theo kế hoạch, không giảm số tiến trình để cho xong và không ngoại suy.

## Giới hạn

- fresh3 đã được dùng để thấy lỗi ở ô (0,2; 0,4), nên không còn là dữ liệu kiểm chứng độc lập cho mọi cách sửa ô đó. Gói 7 cần dữ liệu mới.
- Mạng của gói 1 đến 3 là LFR tổng hợp 1000 đỉnh, gồm đúng năm ô (µt; µw).
- Gói 4 chỉ có 4 mạng chung nhiều protein; bản đồ của gói 5 có 3 mạng mỗi ô; gói 6 có 3 đến 6 mạng mỗi cỡ và chỉ ở µt = µw = 0,3. Các phần này chỉ mô tả.
- FAR là tỉ lệ đỉnh không có cộng đồng bị thêm nhầm, không phải FDP. FAR thấp không bảo đảm FDP thấp, như ô (0,2; 0,4) cho thấy.

## Gói 7: cổng thích nghi, kiểm trên dữ liệu giữ riêng fresh4

Cổng: tính δ̂ = µ̂w − µ̂t từ phủ gốc, không cần nhãn; δ̂ > 0,04 thì dùng NR-Joint, còn lại dùng NR. Ngưỡng 0,04 chọn trên tune2 và lưới 5 × 5, commit khóa, rồi mới sinh 100 mạng fresh4.

Ở 40 mạng có µw > µt (H1). FDP là trung bình theo mạng; gộp là số mức sai trên tổng số mức chấm được:

| thuật toán | FDP: NR → cổng | FDP gộp: NR → cổng | ONMI: cổng − NR | ONMI: cổng − phủ gốc | H1 |
|---|---|---|---|---|---|
| OSLOM | 0,984 → 0,418 | 0,98 → 0,40 | +0,0211 | +0,0023 | đạt |
| SLPA | 0,820 → 0,205 | 0,80 → 0,08 | +0,0296 | +0,0128 | đạt |
| BigCLAM | 0,597 → 0,038 | 0,57 → 0,02 | +0,0314 | +0,0147 | đạt |
| ClusterONE | 0,678 → 0,678 | 0,65 → 0,65 | 0 | +0,0010 | không |
| Infomap | 0,250 → 0,250 | 0,49 → 0,49 | 0 | +0,0015 | không |
| DANMF | 0,457 → 0,451 | 0,44 → 0,41 | +0,0018 | +0,0181 | không |

- **H2 đạt ở cả sáu:** ở 60 mạng µw ≤ µt, cổng không mở lần nào nên kết quả trùng NR.
- **H3 đạt ở cả sáu:** FAR trung bình của cổng cao nhất là 0,030 (ClusterONE, null 20%). Từng đồ thị riêng lẻ có thể lên tới 0,080.
- **Đúng dự đoán ghi trước:** cổng mở ở 40/40 mạng của OSLOM, SLPA, BigCLAM, 1/40 của DANMF, 0/40 của ClusterONE và Infomap. Với ba thuật toán sau, phủ gốc đã hỏng ở các ô này (ONMI dưới 0,25), nên µ̂w − µ̂t tính từ phủ
  không còn phản ánh lệch thật.
- **NR không có cổng làm hại phủ tốt:** ở các ô µw > µt, NR kéo ONMI của OSLOM, SLPA, BigCLAM xuống dưới phủ gốc; cổng đưa trở lại trên phủ gốc. Cột so với phủ gốc tính thêm, không có trong kế hoạch.
- **OSLOM vẫn còn yếu:** 40% số mức cổng thêm là sai.
- **NR-Joint luôn bật** cho FDP thấp hơn ở ClusterONE, Infomap, DANMF, nhưng làm Infomap kém ở ô (0,4; 0,2): 0,665 so với 0,689.
- **Giới hạn:** trong LFR, µt và µw gần như giống nhau ở mọi đỉnh nên δ̂ tách hai nhóm ô rất rõ (từ 0,105 trở lên so với không quá 0,026 ở ba thuật toán trên). Mạng thật không chắc rõ như vậy.

Trên 100 mạng fresh4, các so sánh cũ cho kết quả sau (ONMI):

- **NR so với phủ gốc:** hơn ở năm thuật toán, OSLOM không khác (+0,0027).
- **NR so với FT-1.3:** hơn ở ClusterONE (+0,011) và Infomap (+0,023), bốn thuật toán còn lại không khác. **Cổng so với FT-1.3:** hơn ở năm, DANMF không khác.
- **NR so với FN** (α = 0,02; B = 5): hơn ở DANMF (+0,019), kém ở ClusterONE (−0,006), Infomap phụ thuộc cách xử lý lượt rỗng, giống gói 2. BigCLAM lần này không khác.

Lý thuyết: `THEORY.md` chứng minh FAR kỳ vọng không quá (⌊αm⌋ + 1)/(m + 1) khi điểm hoán đổi được, và cộng thêm khoảng cách biến phân khi không. FAR đo được vượt cận ở 11/36 nhóm, nhiều nhất 0,011.
Cận này nói về FAR, không nói về FDP.

Kiểm tra: `experiments/q1_check7.py` tính lại ngưỡng, mức thêm, FDP, FAR và ONMI của cả 972 tệp bằng mã riêng; trùng khớp.

## Gói 4: bốn mạng protein có trọng số

Gavin, Krogan core, Krogan extended, Collins; nhãn chính CYC2008. n = 4 và các mạng chung nhiều protein nên không kiểm định theo mạng; khoảng 95% là bootstrap theo phức hợp trong từng mạng, chỉ phản ánh việc chọn phức hợp.
384/384 việc của 6 thuật toán và 16/16 việc của DOT-CCM đều chạy xong.

Trung bình 4 mạng. FAR là tỉ lệ đỉnh null bị thêm nhầm khi 20% đỉnh là null:

| thuật toán | ONMI: gốc | NR | FT-1.3 | FN | FAR: NR | FT-1.3 | FN | FDP phần thêm của NR |
|---|---|---|---|---|---|---|---|---|
| OSLOM | 0,497 | 0,495 | 0,501 | 0,494 | 0,017 | 0,003 | 0,049 | 0,70 |
| ClusterONE | 0,667 | 0,667 | 0,671 | 0,655 | 0,031 | 0,004 | 0,061 | 0,66 |
| Infomap | 0,251 | 0,251 | 0,252 | 0,251 | 0,006 | 0,000 | 0,006 | 0,96 |
| SLPA | 0,505 | 0,522 | 0,522 | 0,526 | 0,018 | 0,008 | 0,027 | 0,55 |
| BigCLAM | 0,364 | 0,362 | 0,365 | 0,361 | 0,020 | 0,003 | 0,030 | 0,54 |
| DANMF | 0,522 | 0,539 | 0,539 | 0,538 | 0,016 | 0,006 | 0,020 | 0,50 |

- **NR so với phủ gốc:** khoảng 95% của hiệu ONMI nằm hẳn trên 0 ở 3/4 mạng với SLPA (+0,017) và DANMF (+0,016). OSLOM, ClusterONE, Infomap không khác. BigCLAM nằm hẳn dưới 0 ở 2/4 mạng (−0,002).
  Với nhãn phụ MIPS và SGD, SLPA và DANMF vẫn tăng (+0,011 đến +0,016), thêm ClusterONE tăng ở 2/4 mạng (+0,006 và +0,010).
- **NR so với FT-1.3:** với CYC2008, không mạng nào NR hơn rõ; OSLOM kém ở 2/4 mạng, SLPA ở 1/4. Với nhãn phụ, chỉ ClusterONE hơn rõ, ở 1/4 mạng. FT-1.3 có FAR thấp hơn ở cả sáu và không phải chạy lại thuật toán.
- **FAR của NR** trung bình không quá 0,031 ở cả hai loại null; từng đồ thị cao nhất 0,062. FN vượt 0,05 với ClusterONE.
- **FDP phần thêm của NR cao** (0,50 đến 0,96); FT-1.3 cũng từ 0,45 đến 0,88. Đây là cận trên thô: chỉ 27% đến 55% protein có nhãn, và CYC2008 không đầy đủ.
- **Tinh chỉnh của OSLOM (OSLOM-R) không tốt đều như trên LFR:** kéo ONMI của ClusterONE từ 0,667 xuống 0,533, cũng làm giảm OSLOM, SLPA, DANMF; chỉ tăng ở Infomap và BigCLAM.
- **Cổng của gói 7:** µ̂w − µ̂t âm ở cả 24 phủ (−0,167 đến −0,002), nên cổng không mở và cho kết quả trùng NR.
- **DOT-CCM** (cấu hình v3, chưa chỉnh cho protein): bốn cấu hình gần như bằng nhau, ONMI 0,485 đến 0,489, thấp hơn ClusterONE, DANMF, SLPA và OSLOM. Pha I + NR không khác bản đầy đủ (+0,0005), nên mức hơn thấy ở gói 1
  không lặp lại trên PPI. FAR của Pha I + NR là 0,024.
- **Một lần DOT-CCM hỏng:** ở một trong tám đồ thị null 20% (Krogan extended), Pha I dồn 3381/3672 đỉnh vào một cộng đồng; lần chia kia của cùng mạng cho 234 cộng đồng. Trên cả bốn null toàn phần, Pha I cũng dồn hơn nửa số đỉnh
  vào một cộng đồng, nên FAR 0,000 ở đó chỉ cho biết không có gì để thêm.

Kiểm tra: `experiments/q1_check4.py` tính lại ONMI, FDP, FAR bằng mã riêng cho 5 quy tắc của 6 thuật toán và 4 cấu hình DOT-CCM; trùng khớp. Ngưỡng của DOT-CCM không tính lại được vì tệp thô không lưu điểm từng phần.

## Gói 5: độ nhạy của NR

Thăm dò; NR của bài không đổi. 900/900 việc tỉ lệ rút lại và 750/750 việc EM đều chạy xong.

**Tỉ lệ đỉnh rút lại** (25 mạng fresh3, 25 đồ thị null 20%, 3 lần chia; các phần rời nhau phủ hết đồ thị). Mỗi ô: ONMI / FAR trung bình (đồ thị cao nhất):

| thuật toán | 10% | 20% (NR) | 33% | 50% |
|---|---|---|---|---|
| OSLOM | 0,701 / 0,017 (0,033) | 0,700 / 0,017 (0,035) | 0,699 / 0,023 (0,065) | 0,700 / 0,029 (0,097) |
| ClusterONE | 0,567 / 0,020 (0,043) | 0,570 / 0,027 (0,065) | 0,574 / 0,033 (0,100) | 0,575 / 0,034 (0,120) |
| Infomap | 0,516 / 0,016 (0,038) | 0,513 / 0,010 (0,047) | 0,503 / 0,006 (0,050) | 0,477 / 0,002 (0,023) |
| SLPA | 0,561 / 0,017 (0,042) | 0,560 / 0,015 (0,065) | 0,560 / 0,017 (0,102) | 0,559 / 0,015 (0,153) |
| BigCLAM | 0,618 / 0,022 (0,040) | 0,619 / 0,024 (0,052) | 0,620 / 0,027 (0,057) | 0,621 / 0,027 (0,052) |
| DANMF | 0,443 / 0,022 (0,053) | 0,439 / 0,021 (0,053) | 0,429 / 0,017 (0,048) | 0,425 / 0,013 (0,043) |

- **10% và 20% gần như nhau:** hiệu ONMI từ −0,003 (ClusterONE, có ý nghĩa) đến +0,004 (DANMF, có ý nghĩa). Ở 10%, FAR của đồ thị cao nhất thấp hơn hoặc bằng 20% ở cả sáu, nhưng tốn gấp đôi số lượt chạy.
- **33% và 50% làm hại DANMF** (−0,010 và −0,014) **và Infomap** (−0,037 ở 50%, vì 73% số lượt không còn cộng đồng nào). ClusterONE (+0,005) và BigCLAM (+0,002) tăng nhẹ ở 50%, đổi lại FAR của ClusterONE cao hơn.
- **Với ONMI, đây là ảnh hưởng của tỉ lệ, không phải của số lượt:** giữ đúng 5 lượt ở mọi tỉ lệ thì kết quả giống vậy. Riêng FAR của đồ thị cao nhất thì số lượt có vai trò: SLPA ở 50% là 0,153 với 2 lượt, còn 0,047 với 5 lượt; ClusterONE vẫn 0,120.

**Sàn t₀** (tính lại từ điểm của E34, 100 mạng): từ 0,3 đến 0,7 không đổi gì ở OSLOM, SLPA, BigCLAM, DANMF, vì ngưỡng hiệu chỉnh luôn cao hơn sàn. Sàn 0,5 chỉ quyết định ngưỡng ở ClusterONE (45% số mạng) và Infomap (41%).
Nâng sàn lên 1,0 làm ONMI giảm ở bốn thuật toán, nhiều nhất là Infomap (−0,016); lên 1,3 thì giảm ở năm, Infomap −0,023.

**EM và tỉ phần** (100 mạng):

- Số bước 5, 20, 60, 200; khởi tạo đều hay theo strength; có hay không có thành phần nền: ONMI lệch không quá 0,0008 ở cả sáu thuật toán. 5 bước đã đủ.
- **Bỏ hẳn tỉ phần:** FDP tăng ở cả sáu (OSLOM 0,43 lên 0,66; ClusterONE 0,09 lên 0,28; DANMF 0,10 lên 0,13). ONMI giảm có ý nghĩa ở OSLOM (−0,012), SLPA (−0,011), BigCLAM (−0,008), Infomap (−0,008), nhưng tăng ở DANMF (+0,004).

**Bản đồ (µt; µw)** (75 mạng LFR mới, 25 ô, mỗi ô 3 mạng nên chỉ mô tả):

| thuật toán | µw ≤ µt (15 ô): hiệu ONMI NR − gốc | FDP | µw > µt (10 ô): hiệu ONMI | FDP | số ô giảm |
|---|---|---|---|---|---|
| OSLOM | +0,020 | 0,19 | −0,008 | 0,84 | 7/10 |
| ClusterONE | +0,032 | 0,08 | +0,003 | 0,42 | 2/10 |
| Infomap | +0,087 | 0,18 | +0,017 | 0,54 | 1/10 |
| SLPA | +0,025 | 0,10 | −0,002 | 0,67 | 5/10 |
| BigCLAM | +0,025 | 0,14 | −0,012 | 0,59 | 8/10 |
| DANMF | +0,192 | 0,12 | +0,043 | 0,41 | 1/10 |

Số trong bảng là trung bình các ô. Khi µw ≤ µt, NR tăng ONMI ở 15/15 ô với cả sáu thuật toán. Điểm yếu không chỉ nằm ở ô (0,2; 0,4) mà ở cả nửa µw > µt, càng lệch càng nặng.

Kiểm tra: `experiments/q1_check5.py` tính lại ngưỡng, mức thêm, ONMI, FDP, FAR của mọi dòng điểm, các bảng, bản đồ và viết lại EM từ công thức; trùng khớp. Tính Wilcoxon chính xác thay cho xấp xỉ chuẩn thì 1/96 kết luận đổi:
Infomap ở t₀ = 0,3 từ "không khác" thành "hơn", hiệu chỉ +0,0006.

## Gói 6: FAR, thời gian và bộ nhớ khi N = 5.000 và 10.000

### FAR

6 mạng N = 5.000 (null toàn phần, 20%, 50%) và 3 mạng N = 10.000 (null toàn phần, 20%); 144/144 việc xong. Trung bình trên đồ thị null 20%:

| thuật toán | NR, N = 1.000 | NR, 5.000 | NR, 10.000 | FT-1.3, 5.000 | FN của bài, 5.000 |
|---|---|---|---|---|---|
| OSLOM | 0,017 | 0,011 | 0,017 | 0,009 | 0,097 |
| ClusterONE | 0,027 | 0,038 | 0,035 | 0,017 | 0,157 |
| Infomap | 0,011 | 0,027 | 0,035 | 0,002 | 0,065 |
| SLPA | 0,014 | 0,019 | 0,017 | 0,015 | 0,016 |
| BigCLAM | 0,024 | 0,027 | 0,023 | 0,010 | 0,060 |
| DANMF | 0,020 | 0,018 | 0,018 | 0,035 | 0,011 |

- **NR giữ FAR dưới 0,05 ở mọi trường hợp đã thử:** trung bình cao nhất 0,038, từng đồ thị cao nhất 0,047 (đều là ClusterONE, N = 5.000, null 20%). Ở N = 1.000 một số đồ thị vượt 0,05 (cao nhất 0,168), nhưng cỡ đó thử nhiều đồ thị hơn (62 so với 18 và 6), nên chưa thể kết luận mạng lớn ổn định hơn.
- **FN của bài (B = 2, α = 0,025) vượt 0,05 ở 5/18 tổ hợp:** null 20% với OSLOM, ClusterONE, Infomap, BigCLAM, và null 50% với OSLOM (0,171).
- **FT-1.3** vượt nhẹ 0,05 với DANMF trên null toàn phần (0,058 và 0,054); các trường hợp khác đều dưới.
- **Infomap:** trên null toàn phần và null 50%, cả 5 lượt rút lại đều không còn cộng đồng nào, nên NR không thêm gì. FAR bằng 0 ở đó không cho biết gì thêm về ngưỡng.

Kiểm tra: `experiments/q1_check6.py` chạy lại 5 việc (4 ở N = 5.000, 1 ở N = 10.000) bằng bộ chấm gốc của bài và mã ngưỡng viết riêng: FAR trùng hoàn toàn, ngưỡng lệch không quá 5e-8. Các việc còn lại không tính lại được từ tệp thô, vì tệp chỉ lưu ngưỡng và tỉ lệ.

### Ước tính song song trong bài so với đo thật

Cùng mạng, cùng mã chấm của bài, 156 lượt. Máy hôm đo lại nhanh như hôm đo cho bài: 30 lượt tuần tự, tỉ số trung vị 0,98 (0,96 đến 1,03).

| bộ mạng | lượt | đo thật / ước tính, trung vị (thấp nhất đến cao nhất) | tăng tốc thật | tăng tốc theo ước tính |
|---|---|---|---|---|
| fresh3, N = 1.000 | 60 | 1,16 (1,02 đến 1,22) | 2,6 | 3,1 |
| Twitter | 60 | 1,30 (1,12 đến 26,7) | 2,0 | 2,8 |
| N = 5.000 | 36 | 1,25 (1,11 đến 2,10) | 2,6 | 3,3 |

- **Nguyên nhân chính:** khi chạy cùng lúc, mỗi phần chậm hơn 1,2 đến 1,4 lần so với chạy một mình (trung vị theo bộ). Có thể do các nhân chung bộ nhớ đệm, băng thông bộ nhớ và mức xung; chưa đo riêng từng yếu tố.
  Việc rút 5 đồ thị tuần tự chỉ chiếm 5 đến 19% phần chênh.
- **Theo thuật toán (trung vị), nếu thay số trong bài:** N = 1.000 từ 21 đến 41 giây (bài ước tính 17 đến 36); N = 5.000 từ 148 đến 521 giây (bài ước tính 120 đến 398).
- **Tỉ số rất lớn ở Twitter** là Infomap trên mạng 100 đến 200 đỉnh, tổng dưới 1 giây; phần chênh gồm khoảng 0,5 giây ở lượt chạy gốc, có lẽ là thời gian nạp thư viện. Ở các mạng này chạy song song không có lợi.

### Theo cỡ mạng, bộ chấm nhanh

Trung vị 3 mạng; NR gồm thuật toán gốc, chấm điểm và 5 lượt hiệu chỉnh. Bộ nhớ là PSS đỉnh của cả cây tiến trình ở N = 10.000.

| thuật toán | gốc, 10.000 (giây) | NR 1 nhân: 1.000 / 5.000 / 10.000 | NR 5 nhân: 1.000 / 5.000 / 10.000 | GB, 1 nhân | GB, 5 nhân |
|---|---|---|---|---|---|
| OSLOM | 318 | 57 / 911 / 2.850 | 24 / 351 / 1.046 | 1,1 | 1,7 |
| ClusterONE | 1,8 | 10 / 46 / 98 | 5 / 24 / 51 | 0,9 | 3,3 |
| Infomap | 1,4 | 6 / 33 / 69 | 4 / 20 / 42 | 1,1 | 3,8 |
| SLPA | 15 | 14 / 77 / 158 | 7 / 38 / 77 | 1,2 | 3,3 |
| BigCLAM | 75 | 44 / 275 / 742 | 17 / 109 / 295 | 1,6 | 5,4 |
| DANMF | 340 | 46 / 696 / 2.448 | 19 / 345 / 1.138 | 1,0 | 3,5 |

- **Tổng thời gian tăng gần tuyến tính theo N** với ClusterONE, Infomap, SLPA (số mũ khoảng 1,0) và BigCLAM (1,2); với OSLOM và DANMF số mũ khoảng 1,7, do chính thuật toán gốc.
- **DOT-CCM Pha I + NR:** 726 giây ở N = 1.000 (1 nhân), 307 giây với 5 nhân; 5.872 giây và 4,2 GB ở N = 5.000 (1 mạng, 1 nhân). Chạy 5 nhân ở N = 5.000 và 10.000 thì hết 15 GB bộ nhớ ở cả 4 lượt.
- 1 nhân và 5 nhân cho cùng ngưỡng và cùng danh sách thêm ở 57/57 cặp.

### Chất lượng khi N tăng (ONMI: gốc → NR; trong ngoặc là FT-1.3)

| thuật toán | N = 1.000 | N = 5.000 | N = 10.000 |
|---|---|---|---|
| OSLOM | 0,976 → 0,987 (0,982) | 0,989 → 0,996 (0,995) | 0,994 → 0,998 (0,998) |
| ClusterONE | 0,938 → 0,970 (0,965) | 0,940 → 0,985 (0,984) | 0,942 → 0,991 (0,991) |
| Infomap | 0,845 → 0,951 (0,927) | 0,835 → 0,942 (0,935) | 0,835 → 0,941 (0,936) |
| SLPA | 0,965 → 0,985 (0,982) | 0,958 → 0,986 (0,985) | 0,963 → 0,989 (0,989) |
| BigCLAM | 0,902 → 0,928 (0,923) | 0,644 → 0,646 (0,645) | 0,342 → 0,342 (0,342) |
| DANMF | 0,665 → 0,877 (0,877) | 0,424 → 0,656 (0,657) | 0,251 → 0,412 (0,412) |

- FDP phần thêm không quá 0,09 ở OSLOM, ClusterONE, Infomap, SLPA với cả ba cỡ. Đây là ô dễ (µt = µw = 0,3), không đại diện cho vùng µw > µt.
- **Phủ gốc của BigCLAM và DANMF xấu đi nhiều khi N tăng.** NR hầu như không thêm gì cho BigCLAM (0 đến 11 mức mỗi mạng); với DANMF, FDP lên 0,35 rồi 0,55.
- **FT-1.3 gần như bằng NR ở mạng lớn.** Lợi thế của NR ở đây là FAR được hiệu chỉnh theo từng đồ thị, không phải ONMI.

Kiểm tra: `python3 -m experiments.q1_check6 time` tính lại từ tệp thô các trung vị, tỉ số, tăng tốc, ONMI và số mức thêm đúng, sai; trùng khớp.

## Phạm vi của các kết quả

**Có số liệu ủng hộ:**

- NR giữ FAR trung bình dưới 0,05 trên LFR 1.000 đến 10.000 đỉnh và trên 4 mạng protein; ở N = 5.000, FN thì không.
- Khi µw ≤ µt, NR tăng ONMI ở mọi ô đã thử với cả sáu thuật toán. Bỏ tỉ phần cạnh tranh thì FDP tăng ở cả sáu thuật toán; đổi các chi tiết EM thì kết quả gần như không đổi.
- Cổng µ̂w − µ̂t > 0,04 sửa được lỗi ở vùng µw > µt cho ba thuật toán, kiểm trên dữ liệu giữ riêng.

**Không có số liệu ủng hộ:**

- "NR hơn FN" hay "NR hơn FT-1.3" nói chung. FT-1.3 bằng hoặc gần bằng NR về ONMI trên PPI và ở mạng lớn, và không cần chạy lại.
- "NR kiểm soát FDP". Khi µw > µt, FDP trung bình theo ô từ 0,41 đến 0,84.
- Cổng có ích trên mạng thật: nó không mở lần nào trên PPI.

Hình của gói 4 đến 7: `fig/g4_ppi.png`, `fig/g5_ti_le.png`, `fig/g5_ban_do.png`, `fig/g6_far.png`, `fig/g6_thoi_gian.png`, `fig/g7_cong.png` (vẽ bằng `python3 -m experiments.q1_fig2`).
