# E34. Kiểm chứng quy tắc D trên dữ liệu chưa dùng

Viết và commit trước khi chạy bất kỳ thuật toán nào trên fresh3 và ego_tw. Không đổi quy tắc, tham số, phép thử hay tiêu chí sau khi xem kết quả.
Báo nguyên trạng, kể cả khi âm tính.

## Vì sao có E34

E31 (`DEV_E31_E33.md`) cho thấy quy tắc C của E22 không giữ được mức thêm sai khi trong mạng có cộng đồng thật. E33 chọn trên tune2 quy tắc D, hiệu
chỉnh bằng các đỉnh rút lại giữa cấu trúc thật. E34 kiểm chứng D trên một lô LFR có thiết kế khác mọi lô trước và trên mạng thật chưa dùng, và so D
với các cách hậu xử lý đã công bố.

## Quy tắc D (đã khóa; mã `experiments/explore_final.py`)

1. Cộng đồng được xét: 2..n/2 đỉnh. Điểm của (u, C), u không thuộc C: −log10 p_BH(u, C) × share(u, C), như E20–E24. Chỉ thêm.
2. Chia đỉnh thành 5 phần ngẫu nhiên (seed 51000). Với mỗi phần, rút lại từ CCM(g) mọi cặp có một đầu trong phần, chạy lại thuật toán với cấu hình cũ,
   ghi điểm lớn nhất của từng đỉnh trong phần.
3. Gộp các phần mà thuật toán trả về ít nhất một cộng đồng được xét. Ngưỡng t* là giá trị nhỏ nhất >= 0,5 để tỉ lệ đỉnh gộp có điểm >= t* không quá
   α = 0,02. Không phần nào có cộng đồng được xét: không thêm gì.
4. Thêm u vào C khi điểm >= t*.

## Các cách so sánh

Trên cùng phủ của thuật toán:

- `base`: phủ gốc. `E`: ngưỡng 0,5. `C`: hiệu chỉnh bằng 2 null toàn phần (E22).
- `D_floor`: D nhưng dùng sàn 0,5 khi không phần nào có cộng đồng. `Q05`: ngưỡng cố định 1,301 (mức BH 0,05 nhân share). Chỉ mô tả.
- `FRAC_D`, `PRAW_D`: điểm là phần strength của u đi vào C, hoặc −log10 p thô; hiệu chỉnh đúng như D (cùng các lần chạy lại, cùng α), sàn như E24.
  `FRAC_C`: như E24.
- `LFM`: thêm khi độ thích hợp tăng (E24).
- `OSLOM_R`, `CAS`, `CAS_ADD`: như E32 (τ = 0,10, chọn trên tune1).
- `R_D`: tinh chỉnh bằng OSLOM rồi áp D. Các lần chạy lại của bước 2 cũng qua tinh chỉnh.

## Dữ liệu

- **fresh3** (chính): 100 mạng LFR có trọng số, chồng lấn, N = 1000, sinh bằng đúng binary của các lô trước nhưng thiết kế khác: bậc trung bình 15, bậc
  lớn nhất 60, cộng đồng 10–80 đỉnh, t1 = 2,5, t2 = 1,5; (µt, µw) gồm (0,2; 0,2), (0,4; 0,4), (0,4; 0,2), (0,2; 0,4), (0,5; 0,5); (o_n, o_m) gồm 0, (200; 2),
  (200; 3), (400; 2), (400; 3); 4 bản lặp.
- **ego_tw** (chính): 100 mạng ego Twitter của SNAP (McAuley & Leskovec 2012), tải nguyên bản, lấy ngẫu nhiên (seed cố định) từ 298 mạng có n >= 100 và ít
  nhất 3 circle từ 3 đỉnh trở lên; bỏ hướng của cạnh. Nhãn là các circle, chỉ phủ khoảng một phần ba số đỉnh; chấm trên các đỉnh có nhãn như E25.
- Đã dùng, chỉ mô tả, không đổi kết luận: Facebook (E25), fresh2 (E22, E24), BM1, BM2; N = 5000 nếu máy đủ thời gian.

Null: 12 null toàn phần và null một phần F = 20%, 50% trên 25 mạng bản lặp 1 của fresh3; 25 null toàn phần và 25 null một phần 20% của ego_tw (chọn bằng
seed cố định trong mã); null một phần 20% trên 10 mạng Facebook. F và các phần của D độc lập với nhau.

## Giả thuyết và tiêu chí

ONMI-MGH quy ước drop, ghép cặp theo mạng, Wilcoxon hai phía, BH trong từng nhóm, q = 0,05. Mỗi bộ chính xét riêng. "Đạt" nghĩa là hơn có ý nghĩa ở ít nhất
3/6 thuật toán, không kém có ý nghĩa ở thuật toán nào, và không thiếu thuật toán nào.

- **H1** (có ích): D so với phủ gốc, BH trên 6.
- **H2** (kiểm soát): tỉ lệ đỉnh null bị thêm, trung bình theo đồ thị, không quá 0,05 ở cả 6 thuật toán, xét riêng từng loại null. Xét cho D và R_D.
- **H3** (hơn cách đơn giản): D so với FRAC_D và LFM, BH trên 12.
- **H4** (so với cách đã công bố): D so với OSLOM_R, CAS, CAS_ADD, BH trên 18. Dự đoán từ E32: D hơn CAS, không hơn OSLOM_R.
- **H5** (bổ sung được cho tinh chỉnh): R_D so với OSLOM_R, BH trên 6.

Kết luận của bài:

- H1 và H2 cùng đạt trên fresh3: D là phương pháp chính của bài, được nói là kiểm soát mức thêm sai trong các điều kiện đã thử.
- H2 không đạt ở thuật toán nào thì bài nêu tên thuật toán đó và không nói D kiểm soát được cho nó.
- H1 trên ego_tw không đạt: bài nói lợi ích chỉ thấy trên LFR; nếu có thuật toán kém đi có ý nghĩa thì nêu là gây hại.
- H4 với OSLOM_R không đạt thì bài không được nói lớp tốt hơn tinh chỉnh bằng OSLOM.

Mô tả thêm: Omega, F1, ONF1, độ phủ, ONMI quy ước singletons (OSLOM_R và CAS có thể bỏ đỉnh), phần thêm sai, số mạng không có ngưỡng, thời gian trong
tiến trình. Độ nhạy theo α tính từ điểm đã lưu, không chạy lại.

## Đã xem trước khi viết

- Toàn bộ E20–E33, gồm OSLOM_R và CAS trên fresh2 và Facebook.
- fresh3 và ego_tw: chỉ xem thống kê khi sinh và tải (số đỉnh, bậc, số cộng đồng, độ phủ nhãn). Chưa chạy thuật toán nào.
- Chạy thử mã E34 trên 1 mạng tune2 (Infomap, BigCLAM, và SLPA với null một phần) và 1 mạng Facebook (SLPA): điểm các đỉnh rút lại, ngưỡng C và phủ gốc trùng
  kết quả E33. Đã thấy ngưỡng và số mức thuộc thêm của các mạng này, chưa tính ONMI.

## Kiểm tra

Tính lại số chính từ tệp thô bằng script riêng, không dùng mã chấm của `explore_final`. `pytest tests` trước khi commit mã.
