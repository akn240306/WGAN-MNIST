# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""Small conditional networks for learning WGAN-GP on MNIST."""

# File này giúp Python nhận wgan_gp là một package (gói chứa nhiều module).
# Các import dưới đây cho phép viết: from wgan_gp import ConditionalGenerator.
# Dấu chấm đầu .models nghĩa là tìm models.py bên trong cùng package này.
# Đưa tên hai lớp G/C và hàm tạo mạng từ models.py vào package; chưa tạo đối tượng mạng.
from .models import ConditionalCritic, ConditionalGenerator, build_models
# Đưa hàm gradient_penalty từ module cùng thư mục ra tên wgan_gp.gradient_penalty.
from .gradient_penalty import gradient_penalty
# Đưa ba hàm tính loss/gap ra package để file khác import thuận tiện; chưa tính loss.
from .losses import critic_loss, critic_score_gap, generator_loss

# Tạo list chuỗi __all__: quy định tên được xuất khi dùng from wgan_gp import *.
__all__ = [
    # Ba chuỗi đầu là tên lớp/hàm xây mạng, không phải những mạng đã khởi tạo.
    "ConditionalCritic", "ConditionalGenerator", "build_models",
    # Bốn chuỗi tiếp là tên hàm mục tiêu và GP được package công khai.
    "critic_loss", "critic_score_gap", "generator_loss", "gradient_penalty",
# Kết thúc list; __all__ là list[str] gồm 7 tên, không phải Tensor.
]
