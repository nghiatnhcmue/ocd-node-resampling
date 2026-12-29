# E7. Sai lệch do dùng dữ liệu hai lần có phổ quát không

Viết và commit trước khi chạy. Không đổi thiết kế hay tiêu chí sau khi xem kết quả.

## Đã biết trước khi viết

- E4 (DOT-CCM, 60 đồ thị null tune): tập 2–4 đỉnh do Pha I chọn vượt kiểm định 99,6%, tập cố định 1,9%. Pha II: tỉ lệ
  p ≤ 0,05 là 0,035 với lõi từ dữ liệu, 0,043 với lõi cố định.
- B-score (2010), FOCS (2018), QS-test (2018) đã nêu sai lệch bên trong, và B-score đã nêu phân phối bị cắt đuôi ở đỉnh ngoài.
  Vì vậy hiện tượng không mới; E7 đo mức độ của nó trên nhiều thuật toán, mạng có trọng số, phủ chồng lấn, dưới CCM.
- Chưa chạy thuật toán nào dưới đây trên đồ thị null.

## Thiết kế

- **Null:** 60 đồ thị của E4 (12 mạng tune, 5 rep, seed 7100 + rep), dựng lại.
- **Thuật toán:** OSLOM, ClusterONE, Infomap, SLPA, BigCLAM, DANMF, cấu hình như bài. Bỏ ASLPAw và wGHAC vì mất khoảng
  40 phút mỗi lần. DOT-CCM để đối chiếu: phủ Pha I, rep 0 (cây của E5), không tính vào kết luận.
- **Hai phía, cùng chấm trên h:**
  - *Từ dữ liệu:* chạy thuật toán trên h.
  - *Cố định:* chạy thuật toán trên mạng nguồn; phủ đó độc lập với h.
- **Phép kiểm định:** p compound Poisson dưới CCM khớp trên h, của u với C \ {u}. Bỏ cộng đồng 1 đỉnh và cộng đồng trên n/2
  đỉnh; ghi số bị bỏ.
- **Đo:**
  - *Bên trong:* tỉ lệ p ≤ 0,05 trên các cặp (u, C), u thuộc C; kèm tỉ lệ tập có max p ≤ 0,05, theo cỡ 2–4, 5–20, trên 20.
  - *Bên ngoài:* tỉ lệ p ≤ 0,05 trên các cặp u không thuộc C; kèm tỉ lệ đỉnh được BH theo đỉnh (q = 0,05) thêm sai.
- Trung bình theo mạng nguồn rồi theo 12 mạng. Khoảng tin cậy 95% bằng bootstrap theo 12 mạng (10.000 lần, seed 7400).
  Lượt lỗi của thuật toán được đếm và báo, không thay bằng số khác.

## Tiêu chí

- **Đúng nền:** với phía cố định, tỉ lệ bên trong nằm trong 0,03–0,07. Nếu không, báo lệch nền và không diễn giải tuyệt đối.
- **Trong bị thổi phồng** (một thuật toán): tỉ lệ bên trong từ dữ liệu > max(0,10; 2 × tỉ lệ cố định).
- **Ngoài bị hạ** (một thuật toán): tỉ lệ ngoài từ dữ liệu / cố định < 0,9, và cận trên 95% của tỉ số < 1.
- **Phổ quát:** ít nhất 4 trong 6 thuật toán, tính riêng cho mỗi phía.

## Quyết định

- Trong phổ quát: bài kiểm toán nêu hiện tượng này như kết quả đo trên nhiều thuật toán.
- Ngoài phổ quát: nêu thêm tính bất đối xứng. Nếu không, chỉ nói về DOT-CCM.
- Không phổ quát: câu 3 của bài giới hạn ở DOT-CCM.

## Hạn chế biết trước

- Chỉ có null CCM của mạng tune (LFR); không có mạng thật. Null toàn cục không đại diện cho mạng có cộng đồng.
- OSLOM được thiết kế để ít tìm cụm trên null, nên mẫu của nó có thể rất nhỏ; khi dưới 30 cộng đồng thì chỉ mô tả.
