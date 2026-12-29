# Lý thuyết hiệu chỉnh cho NR và cho cổng

Mã kiểm: `experiments/q1_theory.py`. Số mô phỏng ở `theory_sim.json`, số đo thật ở `theory_real.json`.

## Thiết lập

- G là đồ thị quan sát được, A là thuật toán nền, F ⊂ V là tập đỉnh null: đỉnh không thuộc cộng đồng nào, cạnh của nó sinh theo CCM.
- Điểm của một đỉnh là điểm lớn nhất của nó trên các cộng đồng không chứa nó. Z₀ là điểm của một đỉnh null u ∈ F trong G. Z₁, …, Z_m là điểm của các đỉnh được rút lại, mỗi điểm tính trong đồ thị phần của nó, sau
  khi chạy lại A. m là tổng cỡ của các phần không rỗng (m = n khi mọi phần đều cho cộng đồng).
- Ngưỡng của NR: t̂ là giá trị nhỏ nhất trong {t₀} ∪ {Zᵢ : Zᵢ > t₀} sao cho #{i : Zᵢ ≥ t̂} ≤ k, với k = ⌊αm⌋. Đỉnh u bị thêm sai khi Z₀ ≥ t̂.
- **(E)** (Z₀, Z₁, …, Z_m) hoán đổi được.

## Mệnh đề 1 (cận FAR khi hoán đổi được)

*Với (E), P(Z₀ ≥ t̂) ≤ (k + 1)/(m + 1) ≤ α + (1 − α)/(m + 1). Với mọi tập null F mà mỗi đỉnh thỏa (E), kỳ vọng của FAR không quá cận này.*

Chứng minh. Nếu Z₀ ≥ t̂ thì mọi i có Zᵢ ≥ Z₀ cũng có Zᵢ ≥ t̂, nên #{i : Zᵢ ≥ Z₀} ≤ k. Gọi E_j là biến cố #{i ≠ j : Zᵢ ≥ Z_j} ≤ k, j = 0, …, m. Với mọi giá trị cụ thể của các điểm, kể cả khi có điểm bằng nhau, có
không quá k + 1 chỉ số j thỏa E_j: nếu có k + 2 chỉ số, chỉ số có điểm nhỏ nhất trong chúng có ít nhất k + 1 điểm khác lớn hơn hoặc bằng nó, mâu thuẫn. Vậy Σ_j P(E_j) ≤ k + 1. Do (E), mọi P(E_j) bằng nhau nên
P(Z₀ ≥ t̂) ≤ P(E₀) ≤ (k + 1)/(m + 1) ≤ (αm + 1)/(m + 1). Lấy trung bình theo u ∈ F cho cận của kỳ vọng FAR. ∎

- Sàn t₀ chỉ có thể làm t̂ lớn hơn, nên không làm hỏng cận.
- Với α = 0,02: cận là 0,0210 khi m = 1.000, và 0,0249 khi chỉ một phần không rỗng (m = 200).
- Muốn đúng ≤ α thì thay k bằng ⌊α(m + 1)⌋ − 1. Đây là p-value conformal quen thuộc (1 + #{Zᵢ ≥ Z₀})/(m + 1) (xem Bates và cộng sự 2023). Chênh lệch chỉ là 1/(m + 1) nên không cần đổi NR.

## Mệnh đề 2 (khi chỉ gần hoán đổi được)

*Gọi Z⁽ⁱ⁾ là vectơ Z sau khi đổi chỗ Z₀ và Zᵢ. Không cần (E), P(Z₀ ≥ t̂) ≤ (k + 1)/(m + 1) + (1/(m + 1)) Σᵢ d_TV(Z, Z⁽ⁱ⁾).*

Chứng minh. E₀ tính trên Z⁽ⁱ⁾ chính là Eᵢ tính trên Z, nên P(E₀) ≤ P(Eᵢ) + d_TV(Z, Z⁽ⁱ⁾), và đẳng thức hiển nhiên khi i = 0. Cộng theo i = 0, …, m rồi dùng Σᵢ P(Eᵢ) ≤ k + 1. ∎

Đây là dạng không trọng số của kết quả trong Barber, Candès, Ramdas và Tibshirani (2023), viết lại cho ngưỡng của NR.

**(E) không đúng tuyệt đối ở NR**, vì ba lý do: trong đồ thị phần có 20% đỉnh bị rút lại cùng lúc, còn trong G thì không; phủ A(G_k) khác A(G); và việc bỏ phần rỗng là một phép chọn. Mệnh đề 2 nói FAR vượt cận nhiều nhất
bằng mức khác nhau đó. Mệnh đề không cho biết mức này lớn bao nhiêu; phải đo.

## Mệnh đề 3 (cổng)

*Cho λ = λ(G) là hàm của đồ thị quan sát được, được cố định trước khi hiệu chỉnh. Nếu với mỗi λ các điểm (1 − λ)C + λ·JOINT thỏa (E) có điều kiện theo λ, thì cận của mệnh đề 1 giữ nguyên. Nếu cổng được chọn trong L phương án
bằng chính các điểm hiệu chỉnh thì chỉ còn bảo đảm L(k + 1)/(m + 1).*

Chứng minh. Phần đầu: áp mệnh đề 1 có điều kiện theo λ rồi lấy kỳ vọng. Phần sau: P(Z₀ ≥ t̂ của phương án được chọn) ≤ Σ_l P(Z₀⁽ˡ⁾ ≥ t̂_l). ∎

Vì vậy quy tắc cổng được khóa trên dữ liệu phát triển (tune2, grid4), và λ chỉ tính từ phủ gốc, không nhìn điểm hiệu chỉnh. λ có phụ thuộc vào chính u, nhưng chỉ qua trung bình trên khoảng n đỉnh.

## Điều các mệnh đề này KHÔNG nói

- **Không phải FDP.** Chúng chỉ nói về đỉnh không có cộng đồng nào. Một đỉnh có cộng đồng thật vẫn có thể bị thêm vào sai cộng đồng; ở ô (µt; µw) = (0,2; 0,4) đó là lỗi chính, dù FAR vẫn đạt.
- Cận là cho kỳ vọng, không cho từng đồ thị. Một đồ thị riêng lẻ có thể vượt (SLPA: tới 0,168 ở null 50% của fresh3).
- Khi mọi phần đều rỗng, NR không thêm gì: FAR bằng 0 nhưng cũng không khôi phục được gì.

## Kiểm bằng mô phỏng và bằng số đo

**Mô phỏng.** 100.000 lặp mỗi dòng ở hai bảng đầu (sai số chuẩn khoảng 0,0005 khi tỉ lệ gần 0,02), 20.000 ở bảng cuối (khoảng 0,001). Điểm có 30% bằng 0 và phụ thuộc nhau qua một yếu tố chung của đồ thị.

Hoán đổi được:

| m | sàn t₀ | quy tắc của NR | quy tắc (1 + #)/(m + 1) | cận mệnh đề 1 |
|---|---|---|---|---|
| 50 | không | 0,0403 | 0,0201 | 0,0392 |
| 50 | 0,5 | 0,0370 | 0,0191 | 0,0392 |
| 200 | không | 0,0250 | 0,0204 | 0,0249 |
| 200 | 0,5 | 0,0246 | 0,0195 | 0,0249 |
| 600 | không | 0,0224 | 0,0207 | 0,0216 |
| 600 | 0,5 | 0,0216 | 0,0200 | 0,0216 |
| 1000 | không | 0,0208 | 0,0198 | 0,0210 |
| 1000 | 0,5 | 0,0199 | 0,0189 | 0,0210 |

Cận gần như đạt dấu bằng khi không có sàn, nên không thể siết thêm. Hai dòng nhỉnh hơn cận (m = 50 và 600, không sàn) lệch dưới 2 sai số chuẩn.

Đỉnh cần kiểm có phân bố lệch với xác suất ε (m = 1.000):

| ε | quy tắc của NR | cận mệnh đề 2 |
|---|---|---|
| 0,00 | 0,0205 | 0,0210 |
| 0,01 | 0,0311 | 0,0310 |
| 0,03 | 0,0500 | 0,0509 |
| 0,10 | 0,1204 | 0,1209 |

Chọn trong L cổng (m = 200):

| L | chọn trên phần tách riêng | chọn trên chính các điểm hiệu chỉnh, trường hợp xấu nhất | cận khi tách riêng | L lần cận |
|---|---|---|---|---|
| 1 | 0,0265 | 0,0265 | 0,0249 | 0,0249 |
| 2 | 0,0237 | 0,0475 | 0,0249 | 0,0498 |
| 5 | 0,0233 | 0,1201 | 0,0249 | 0,1244 |
| 9 | 0,0236 | 0,2022 | 0,0249 | 0,2239 |

**Số đo.** FAR trung bình của NR trừ cận mệnh đề 1 (m là tổng cỡ các phần không rỗng của từng đồ thị; mọi phần rỗng thì cận bằng 0). Số dương là phần mệnh đề 1 không giải thích được, tức cận dưới cho khoảng cách trong mệnh đề 2.

| null | thuật toán | fresh3: FAR | fresh3: FAR − cận | fresh4: FAR | fresh4: FAR − cận |
|---|---|---|---|---|---|
| null toàn phần | OSLOM | 0,0000 | +0,0000 | 0,0000 | +0,0000 |
| null toàn phần | ClusterONE | 0,0012 | −0,0198 | 0,0017 | −0,0193 |
| null toàn phần | Infomap | 0,0000 | −0,0021 | 0,0000 | −0,0021 |
| null toàn phần | SLPA | 0,0210 | +0,0005 | 0,0078 | −0,0124 |
| null toàn phần | BigCLAM | 0,0229 | +0,0019 | 0,0207 | −0,0003 |
| null toàn phần | DANMF | 0,0197 | −0,0013 | 0,0252 | +0,0042 |
| null 20% | OSLOM | 0,0174 | −0,0036 | 0,0150 | −0,0060 |
| null 20% | ClusterONE | 0,0272 | +0,0062 | 0,0296 | +0,0086 |
| null 20% | Infomap | 0,0114 | −0,0054 | 0,0090 | −0,0049 |
| null 20% | SLPA | 0,0144 | −0,0073 | 0,0128 | −0,0086 |
| null 20% | BigCLAM | 0,0240 | +0,0030 | 0,0256 | +0,0046 |
| null 20% | DANMF | 0,0202 | −0,0008 | 0,0174 | −0,0036 |
| null 50% | OSLOM | 0,0307 | +0,0113 | 0,0294 | +0,0083 |
| null 50% | ClusterONE | 0,0069 | −0,0141 | 0,0072 | −0,0138 |
| null 50% | Infomap | 0,0010 | −0,0045 | 0,0013 | −0,0032 |
| null 50% | SLPA | 0,0181 | −0,0023 | 0,0152 | −0,0064 |
| null 50% | BigCLAM | 0,0245 | +0,0035 | 0,0218 | +0,0008 |
| null 50% | DANMF | 0,0180 | −0,0030 | 0,0198 | −0,0011 |

FAR vượt cận ở 11/36 nhóm, nhiều nhất 0,0113 (OSLOM, null 50%). Việc hoán đổi vì vậy không đúng tuyệt đối, nhưng phần lệch nhỏ: FAR trung bình cao nhất là 0,031, so với mức đặt 0,02.
Các nhóm vượt gần như lặp lại ở hai lô độc lập: OSLOM với null 50%, ClusterONE với null 20%, BigCLAM với null 20% và 50%.

## Nguồn

- Barber, R. F., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *Annals of Statistics* 51(2), 816–845. https://doi.org/10.1214/23-AOS2276
- Bates, S., Candès, E., Lei, L., Romano, Y., Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics* 51(1), 149–178. https://doi.org/10.1214/22-AOS2244
