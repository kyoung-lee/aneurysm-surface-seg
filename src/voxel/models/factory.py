def build_model(mcfg):
    arch = mcfg["arch"]
    if arch == "dense_unet3d":
        from voxel.models.dense_unet import DenseAdapter, DenseUNet3D
        net = DenseUNet3D(mcfg["in_channels"], mcfg["out_channels"], tuple(mcfg["channels"]),
                          mcfg.get("gn_groups", 8))
        return DenseAdapter(net)
    if arch == "minkunet18a":
        from voxel.models.minkunet import MinkAdapter, build_minkunet18a
        return MinkAdapter(build_minkunet18a(mcfg["in_channels"], mcfg["out_channels"], D=3))
    if arch == "sscn_unet_adapted":
        from voxel.models.sscn import SSCNAdapter, SSCNUNet
        return SSCNAdapter(SSCNUNet(mcfg["in_channels"], mcfg["out_channels"],
                                    tuple(mcfg["planes"]), mcfg["reps"],
                                    mcfg.get("bn_momentum", 0.01)))
    raise ValueError(f"unknown arch {arch}")


def count_parameters(module):
    return sum(p.numel() for p in module.parameters()), \
        sum(p.numel() for p in module.parameters() if p.requires_grad)
