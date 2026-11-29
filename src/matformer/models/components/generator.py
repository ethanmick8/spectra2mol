import torch.nn as nn

class ResnetBlock(nn.Module):
    """Residual block"""
    
    def __init__(self, dim):
        """Initializes a resnet block
        
        Parameters:
            dim (int) : number channels in the convolution layer
            
        Returns:
            Block of two 3x3 refectionpad-conv-instancenorm layers.
        """
        super(ResnetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad1d(1),
            nn.Conv1d(dim, dim, 3, 1),
            nn.InstanceNorm1d(dim),
            nn.ReLU(inplace=True),
            
            nn.ReflectionPad1d(1),
            nn.Conv1d(dim, dim, 3, 1),
            nn.InstanceNorm1d(dim)
        )
        
    def forward(self, x):
        return self.conv_block(x) + x
    
def ConvBlock(channels_out):
    channels_in = channels_out // 2
    return (
        nn.Conv1d(channels_in, channels_out, kernel_size=3, stride=2, padding=1),
        nn.InstanceNorm1d(channels_out),
        nn.ReLU(inplace=True)
    )

def ConvTranposeBlock(channels_out):
    channels_in = channels_out * 2
    return (
        nn.ConvTranspose1d(channels_in, channels_out, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.InstanceNorm1d(channels_out),
        nn.ReLU(inplace=True)            
    )

def get_model():
    model = nn.Sequential(
        # first block
        nn.ReflectionPad1d(3),
        nn.Conv1d(1, 64, kernel_size=7, stride=1),
        nn.InstanceNorm1d(64),
        nn.ReLU(inplace=True),
        
        # Conv Blocks
        *ConvBlock(128),
        *ConvBlock(256),
        
        # Residual blocks
        *[ResnetBlock(256) for i in range(9)],
        
        # transpose
        *ConvTranposeBlock(128),
        *ConvTranposeBlock(64),
        
        # final block
        nn.ReflectionPad1d(3),
        nn.Conv1d(64, 1, kernel_size=7, stride=1),
        nn.Tanh()
    )
    return model