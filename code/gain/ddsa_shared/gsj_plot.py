import torch
import cartopy.feature as cfeature
import cartopy.crs as ccrs    
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import os
from math import gcd

def to_nparray(*args):
    result = []
    for arg in args:
        if isinstance(arg, np.ndarray):
            pass  # 已经是 numpy，无需转换
        elif isinstance(arg, torch.Tensor):
            arg = arg.detach().cpu().numpy()
        elif isinstance(arg, xr.DataArray):
            arg = arg.values  # 提取 numpy 数组
        elif isinstance(arg, (list, tuple)):
            arg = np.array(arg)  # 列表/元组转 numpy
        else:
            # 其他类型（标量等）尝试转换
            arg = np.array(arg)
        result.append(arg)
    return result[0] if len(result) == 1 else tuple(result)

# For basemap plot
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter
import matplotlib.ticker as mticker
from cartopy.mpl.geoaxes import GeoAxes
import cartopy.io.shapereader as shpreader


def see_diff2d(arr1, arr2, figsize=None, titles=None, cmaps=None, colorbars=True, show_rmse=True, title=None):
    """
    比较两个2D数组，绘制三个填色图：arr1, arr2, 和 arr1-arr2
    
    Args:
        arr1: 第一个2D数组 (np.ndarray/torch.Tensor/xr.DataArray)
        arr2: 第二个2D数组 (np.ndarray/torch.Tensor/xr.DataArray)
        figsize: 图像尺寸，默认自动计算
        titles: 三个子图的标题，默认为 ['Array 1', 'Array 2', 'Difference']
        cmaps: 三个子图的colormap，默认为 ['viridis', 'viridis', 'RdBu_r']
        colorbars: 是否显示colorbar，默认为 True
        show_rmse: 是否在差值图标题中显示RMSE，默认为 True
        title: 全局标题（figure title），默认为 None
    """
    # 转换为numpy数组
    arr1 = to_nparray(arr1)
    arr2 = to_nparray(arr2)
    
    # 形状检查
    if arr1.shape != arr2.shape:
        raise ValueError(f"Shape mismatch: arr1 shape {arr1.shape} vs arr2 shape {arr2.shape}")
    
    if arr1.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got arr1.ndim={arr1.ndim}, arr2.ndim={arr2.ndim}")
    
    # 确保是numpy数组（处理xarray的情况）
    arr1 = np.asarray(arr1)
    arr2 = np.asarray(arr2)
    
    # 计算差值和RMSE
    diff = arr1 - arr2
    rmse = np.sqrt(np.nanmean(diff ** 2))
    
    # 将误差为0的位置设为nan（用于显示为白色）
    diff_display = diff.copy()
    diff_display[np.isclose(diff_display, 0)] = np.nan
    
    # 设置默认值
    if titles is None:
        if show_rmse:
            titles = ['Array 1', 'Array 2', f'Difference (arr1 - arr2)\nRMSE: {rmse:.4f}']
        else:
            titles = ['Array 1', 'Array 2', 'Difference (arr1 - arr2)']
    elif show_rmse and len(titles) == 3:
        # 如果用户提供了titles但show_rmse=True，自动在第三个标题添加RMSE
        if 'RMSE' not in titles[2]:
            titles[2] = f'{titles[2]}\nRMSE: {rmse:.4f}'
    
    if cmaps is None:
        cmaps = ['viridis', 'viridis', 'RdBu_r']
    
    # 自动计算图像尺寸
    if figsize is None:
        h, w = arr1.shape
        aspect_ratio = h / w
        fig_width = 15
        fig_height = fig_width / 3 * aspect_ratio + 1  # 3个子图并排，加上colorbar空间
        figsize = (fig_width, fig_height)
    
    # 创建图形和子图
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 绘制三个填色图
    data_list = [arr1, arr2, diff_display]
    for i, (ax, data, subplot_title, cmap) in enumerate(zip(axes, data_list, titles, cmaps)):
        im = ax.imshow(data[::-1], cmap=cmap, aspect='auto')
        ax.set_title(subplot_title, fontsize=12)
        if colorbars:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # 设置全局标题
    if title is not None:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def sees(*data_list, ncols=5, savepath=None, title=None, CMAP='viridis', 
         subtitles=None, global_colorbar=True, vmin=None, vmax=None):
    '''
    可视化多个 2D 数组（不定数量），支持 xr.DataArray/torch.Tensor/np.ndarray
    
    Args:
        *data_list: 不定数量的 2D 数组
        ncols: 每行显示的图像数量
        savepath: 保存路径，None 则不保存
        title: 总标题
        CMAP: 颜色映射 ('viridis', 'gray', 'RdBu_r', 'jet' 等)
        subtitles: 每个子图的标题列表，None 则使用默认编号
        global_colorbar: 是否使用统一 colorbar（默认 True）
        vmin, vmax: 统一 colorbar 的范围，None 则自动计算
    '''
    print('\nDrawing multiple 2D arrays...')
    n_imgs = len(data_list)
    assert n_imgs > 0, '至少需要输入一个 2D 数组'
    # 转换所有输入为 numpy
    processed_data = []
    for i, data in enumerate(data_list):
        # 处理 PyTorch Tensor
        if torch is not None and isinstance(data, torch.Tensor):
            if data.requires_grad:
                data = data.detach()
            if data.dtype in [torch.bfloat16, torch.float16]:
                data = data.float()
            data = data.cpu().numpy()
        # 处理 xarray DataArray
        elif hasattr(data, 'values'):  # xr.DataArray
            data = data.values
        # 确保是 numpy
        data = np.asarray(data)
        assert data.ndim == 2, f'第 {i+1} 个输入必须是 2D，当前为 {data.ndim}D'
        processed_data.append(data)
    # 计算全局 vmin/vmax（用于统一 colorbar）
    if global_colorbar and (vmin is None or vmax is None):
        all_values = np.concatenate([d.flatten() for d in processed_data])
        vmin = vmin if vmin is not None else np.nanpercentile(all_values, 1)
        vmax = vmax if vmax is not None else np.nanpercentile(all_values, 99)
    # 计算布局
    rows = max(1, (n_imgs + ncols - 1) // ncols)
    cols = min(ncols, n_imgs)
    # 计算图像大小
    fig_width = cols * 4
    fig_height = rows * 3.5
    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), 
                             squeeze=False)
    axes = axes.flatten()
    # 绘制每个子图
    for i, data in enumerate(processed_data):
        ax = axes[i]
        # 判断是否翻转（保持与 see 函数一致）
        im = ax.imshow(data[::-1], cmap=CMAP, vmin=vmin, vmax=vmax)
        # 设置子标题
        if subtitles is not None and i < len(subtitles):
            ax.set_title(subtitles[i], fontsize=10)
        else:
            ax.set_title(f'#{i+1} [{data.shape[0]}×{data.shape[1]}] '
                        f'μ={np.nanmean(data):.2f} σ={np.nanstd(data):.2f}', 
                        fontsize=9)
        ax.axis('off')
        # 每个子图单独的 colorbar（如果不用全局 colorbar）
        if not global_colorbar:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    if global_colorbar:
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cbar_ax, label='Value')
    plt.tight_layout(rect=[0, 0, 0.9, 0.98] if global_colorbar else None)
    if title:
        fig.suptitle(title, fontsize=14, y=0.99)
    if savepath:
        os.makedirs(os.path.dirname(savepath) if os.path.dirname(savepath) else '.', 
                   exist_ok=True)
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f'Saved to {savepath}')
    plt.show()
    plt.close()


def see(data, ncols=5, savepath=None, title=None, CMAP='viridis', share_colorbar=False):
    '''
    Args:
        data: 1D,2D,3D,4D array in xr.Dataarray/torch.tensor/np.ndarray
        ncols: n of graphs in a line
        savepath: path to save the figure, None for not saving
        title: title of the figure, None for not adding
        CMAP:
            - 'viridis'
            - 'gray'
        share_colorbar:
            - False (default): 每个子图独立 colorbar
            - True: 全局统一 colorbar，所有子图使用相同的 vmin/vmax
    '''
    print('\nDrawing...')

    # 处理 PyTorch Tensor
    if torch is not None and isinstance(data, torch.Tensor):
        if data.requires_grad:
            data = data.detach()
        if data.dtype in [torch.bfloat16, torch.float16]:
            data = data.float()
            print(f"Converted from {data.dtype} to float32 for visualization")
        data = data.cpu().numpy()

    # 处理 xarray
    if isinstance(data, xr.DataArray):
        data = data.values

    assert data.ndim in [1, 2, 3, 4], 'data dim must be 1,2,3,4'

    fig = None

    if data.ndim == 1:
        plt.figure(figsize=(10, 4))
        plt.plot(data)
        if title:
            plt.title(title, fontsize=12)

    elif data.ndim == 2:
        h, w = data.shape
        aspect_ratio = h / w
        fig_width = 10
        fig_height = fig_width * aspect_ratio
        plt.figure(figsize=(fig_width, fig_height))
        plt.imshow(data[::-1], cmap=CMAP)
        plt.colorbar(fraction=0.03, pad=0.02)
        if title:
            plt.title(title, fontsize=12)

    elif data.ndim == 3:
        num_slices = data.shape[0]
        rows = max(1, (num_slices + ncols - 1) // ncols)
        cols = min(ncols, num_slices)
        fig_width = cols * 6
        fig_height = rows * 4
        fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height))

        if share_colorbar:
            vmin, vmax = data.min(), data.max()

        for i in range(num_slices):
            ax = axes.flat[i] if num_slices > 1 else axes
            im = ax.imshow(data[i, ::-1], cmap=CMAP,
                           vmin=vmin if share_colorbar else None,
                           vmax=vmax if share_colorbar else None)
            ax.set_title(f'Slice {i} {data[i, ::-1].mean():.2f}')
            ax.axis('off')
            if not share_colorbar:
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

        # 隐藏空白子图
        total_axes = rows * cols
        if num_slices > 1:
            for j in range(num_slices, total_axes):
                axes.flat[j].axis('off')

        if share_colorbar:
            fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)

        plt.tight_layout()

        if title:
            fig.suptitle(title, fontsize=min(fig_width * 1.2, 20), y=1.02)

    elif data.ndim == 4:
        print(f'[see] 4D input: shape={tuple(data.shape)}. Only the first batch (batch=0) is visualized.')
        num_slices = data.shape[1]
        rows = max(1, (num_slices + ncols - 1) // ncols)
        cols = min(ncols, num_slices)
        fig_width = cols * 6
        fig_height = rows * 4
        fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height))

        if share_colorbar:
            vmin, vmax = data[0].min(), data[0].max()

        for i in range(num_slices):
            ax = axes.flat[i] if num_slices > 1 else axes
            im = ax.imshow(data[0, i, ::-1], cmap=CMAP,
                           vmin=vmin if share_colorbar else None,
                           vmax=vmax if share_colorbar else None)
            ax.set_title(f'Channel {i} {data[0, i, ::-1].mean():.2f}')
            ax.axis('off')
            if not share_colorbar:
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

        # 隐藏空白子图
        total_axes = rows * cols
        if num_slices > 1:
            for j in range(num_slices, total_axes):
                axes.flat[j].axis('off')

        if share_colorbar:
            fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)

        plt.tight_layout()

        if title:
            fig.suptitle(title, fontsize=min(fig_width * 1.2, 20), y=1.02)

    # 保存和显示（先 save 后 show，避免 show 清空 figure 导致 save 空白）
    if savepath:
        dir_name = os.path.dirname(savepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f'Saved to {savepath}')
    else:
        plt.show()
    plt.close()


def create_subplots(n, ncols=5, subfig_scale=(4, 3), figtitle=None, wspace=0.2, hspace=0.2, top=0.96,
                    add_geo=False, extent = [-180,180,-90,90] ,add_province=False, lon_interval=30, lat_interval=30):
    """
    Args:
        n : 需要显示的子图总数
        ncols : 每行最多显示的子图数
        subfig_scale : 单个子图的尺寸基准 (宽度, 高度)
        wspace : 子图之间的水平间距（相对于子图宽度）
        hspace : 子图之间的垂直间距（相对于子图高度）
        top    : 子图顶部与画布顶部的间距（相对于画布高度），用来给figtitle预留位置
    Returns:
        tuple:
            - fig :fig subject
            - axes :(n//ncols,ncols) matplotlib的图和轴对象
            - 用法，可以for ax in axes.flatten()
    """
    # 计算行列数
    rows = max(1, (n + ncols - 1) // ncols)
    cols = min(ncols, n)
    
    # 计算画布尺寸（考虑间距）
    if not add_geo:
        base_width = cols * subfig_scale[0]
        base_height = rows * subfig_scale[1]
    else: 
        lon_span = extent[1] - extent[0]
        lat_span = extent[3] - extent[2]
        g = gcd(int(lon_span), int(lat_span))
        width_ratio = lon_span / g
        height_ratio = lat_span / g
        center_lat = (extent[2] + extent[3]) / 2
        width_ratio *= np.cos(np.radians(center_lat))
        single_height = subfig_scale[1]
        single_width = single_height * width_ratio / height_ratio
        base_width = cols * single_width
        base_height = rows * single_height

    # 减小总尺寸以补偿间距
    fig_width = base_width * (1 - wspace * 0.3)
    fig_height = base_height * (1 - hspace * 0.3)
    
    # 创建子图
    if add_geo:
        fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height),
                                 subplot_kw={'projection': ccrs.PlateCarree()},
                                 gridspec_kw={'wspace': wspace * 0.6, 'hspace': hspace,'top':top})
        
        if n == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

        for ax in axes.flat:
            basemap(ax,extent=extent,add_province=add_province,lon_interval=lon_interval,lat_interval=lat_interval)

    else:
        fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height),
                                 gridspec_kw={'wspace': wspace, 'hspace': hspace,'top':top})
    
        # 统一转换为2D数组格式
        if n == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

    # 删除多余子图
    for j in range(n, rows*cols):
        fig.delaxes(axes.flat[j])
    
    if figtitle:
        fig.suptitle(figtitle, fontsize=14)

    return fig, axes


def basemap(ax, title=None, extent=None, add_border=True, add_province=False, add_color=True, lon_interval=20, lat_interval=10):
    """
    给ax添加中国省界的底图
    
    Args:
        ax : cartopy GeoAxes
            地图坐标轴
        title : str, optional
            ax对应的子图标题，如果是多子图状态。如果仅仅单个子图，那么这里会作为整个图的标题。等价于fig.title
        extent : list, optional
            地图范围 [lon_min, lon_max, lat_min, lat_max]
            默认: None (不设置范围)
        lon_interval : float, optional
            经度线间隔（默认5度）
        lat_interval : float, optional
            纬度线间隔（默认5度）
    """
    
    # ⭐ 检查是否是 GeoAxes（有 projection）
    if not isinstance(ax, GeoAxes):
        raise TypeError(
            "❌ Error: ax 必须是 cartopy GeoAxes！\n"
            "请在创建时添加 projection，例如：\n"
            "  ax = fig.add_subplot(111, projection=ccrs.PlateCarree())\n"
            "或者使用 create_map_axes() 函数自动创建"
        )
    
    if add_province:
        provinces_shp = shpreader.natural_earth(
                resolution='10m',
                category='cultural',
                name='admin_1_states_provinces'  # 面状，不是 _lines
            )
        import geopandas as gpd
        gdf = gpd.read_file(provinces_shp)
        # 筛选中国省份
        china_provinces = gdf[
            (gdf['admin'] == 'China') | 
            (gdf['adm0_a3'] == 'CHN')
        ]
        # 绘制省界
        ax.add_geometries(
            china_provinces.geometry,
            ccrs.PlateCarree(),
            facecolor='none',
            edgecolor='black',
            linewidth=0.5
        )

    # 添加地图要素
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'))
    if add_border:
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle=':')
    if add_color:
        ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='lightgray')
        ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='lightblue')
    
    # 设置地图范围
    if extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # ⭐ 网格线（关键修改）
    gl = ax.gridlines(
        draw_labels=True, 
        alpha=0.3, 
        linestyle='--', 
        linewidth=0.5,
        color='gray'
    )
    
    # ⭐⭐⭐ 设置经纬度刻度间隔
    gl.xlocator = mticker.MultipleLocator(lon_interval)  # 经度间隔
    gl.ylocator = mticker.MultipleLocator(lat_interval)  # 纬度间隔
    
    # 标签格式
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 8}
    gl.ylabel_style = {'size': 8}
    gl.xformatter = LongitudeFormatter(number_format='.1f')
    gl.yformatter = LatitudeFormatter(number_format='.1f')
    
    if title:
        ax.set_title(title, fontsize=12, fontweight='bold')


def see_hist(data):
    '''
    Args:
        data: 1/2/3/4D np.ndarray  用户应该外部处理好维度的事儿。
    Returns:
        none: Directly show the image, this one should be run in a jupyter notebook.
    '''
    data = to_nparray(data)
    data = np.where(~np.isfinite(data),0,data)
    if data.ndim==1: 
        data = data.reshape(1,data.shape[0])
    if data.ndim==2:
        data = data.reshape(1,data.shape[0],data.shape[1])
    if data.ndim==3:
        fig,axes = create_subplots(data.shape[0],5, hspace=0.25)
        for i, ax in enumerate(axes.flatten()):               # 一维遍历
            if i<data.shape[0]:
                ax.hist(data[i].flatten())
                ax.set_title(f'channel{i} min:{np.min(data[i]):.2f},max:{np.max(data[i]):.2f}')
                ax.set_yticklabels([])
        fig.show()
    elif data.ndim==4:
        fig,axes = create_subplots(data.shape[1],5, hspace=0.25)
        for i, ax in enumerate(axes.flatten()):               # 一维遍历
            if i < data.shape[0]:
                ax.hist(data[:,i].flatten())
                ax.set_title(f'channel{i} min:{np.min(data[:,i]):.2f},max:{np.max(data[:,i]):.2f}')
                ax.set_yticklabels([])
        fig.show()


def see_rmse(preder,p_preder,data,title=None,savepath=None):
    loss_fn = torch.nn.MSELoss()
    fig,axes = create_subplots(data.shape[1],5)
    for i, ax in enumerate(axes):                   # 一维遍历
        im = ax.contourf(data[0,i].cpu().numpy())
        ax.set_title(f'channel{i} mse:{loss_fn(preder[0,i],p_preder[0,i]).item():.3f}')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title,y=1.05,fontsize=16,va='bottom') if title else None
    fig.show() if savepath is None else fig.savefig(savepath,bbox_inches='tight')


def see_images(img_data, labels=None, class_names=None, max_images=16, title=None):
    """
    显示CIFAR-10图片，自动检测形状并应用单张或批量显示. 把三个通道压缩到一起的那种真实世界图片。

    Args:
        img_data: 形状为(3, 32, 32)的单张图片或(batch_size, 3, 32, 32)的批量图片
        labels: 对应的标签(可选)
        class_names: 类别名称列表(可选)
        max_images: 最大显示图片数量(仅批量显示时有效)
        title: 图片标题(仅单张图片显示时有效)
    """
    # 如果是PyTorch张量，转换为numpy数组
    if hasattr(img_data, 'detach'):
        img_data = img_data.detach().cpu().numpy()
    
    # 如果值范围是[-1, 1]，转换为[0, 1]
    if img_data.min() < 0:
        img_data = img_data / 2 + 0.5
    
    # 确保值在[0, 1]范围内
    img_data = np.clip(img_data, 0, 1)
    
    # 判断是单张图片还是批量图片
    if len(img_data.shape) == 3:  # 单张图片 (3, 32, 32)
        # 从(3, 32, 32)转换为(32, 32, 3)用于matplotlib显示
        img = np.transpose(img_data, (1, 2, 0))
        
        # 显示图片
        plt.figure(figsize=(2, 2))
        plt.imshow(img)
        if title:
            plt.title(title)
        plt.axis('off')
        plt.show()
    
    else:  # 批量图片 (batch_size, 3, 32, 32)
        # 限制显示的图片数量
        batch_size = min(len(img_data), max_images)
        
        # 计算网格大小
        cols = int(np.ceil(np.sqrt(batch_size)))
        rows = int(np.ceil(batch_size / cols))
        
        # 创建子图
        fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i in range(batch_size):
            row, col = i // cols, i % cols
            img = np.transpose(img_data[i], (1, 2, 0))
            
            axes[row, col].imshow(img)
            axes[row, col].axis('off')
            
            # 如果提供了标签和类别名称，显示类别名称
            if labels is not None and class_names is not None:
                axes[row, col].set_title(class_names[labels[i]])
        
        # 隐藏多余的子图
        for i in range(batch_size, rows * cols):
            row, col = i // cols, i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.show()


def ax_contourf(ax, lons, lats, data, title=None, **kwargs):
    """lons, lats 必须是 meshgrid 后的 2D 数组"""
    cf = ax.contourf(lons, lats, data, 
                     transform=ccrs.PlateCarree(), 
                     **kwargs)
    if title: ax.set_title(title)
    return cf


def ax_contour(ax, lons, lats, data, title=None, **kwargs):
    """lons, lats 必须是 meshgrid 后的 2D 数组"""
    cf = ax.contour(lons, lats, data, 
                     transform=ccrs.PlateCarree(), 
                     **kwargs)
    if title: ax.set_title(title)
    return cf


def ax_scatter(ax, lons, lats, data=None, title=None, **kwargs):
    """
    绘制散点
    lons, lats: 1D 数组 (站点位置)
    data: 可选。如果传入，则作为颜色 c 参数
    """
    if data is not None:
        ax.scatter(lons, lats, c=data, transform=ccrs.PlateCarree(), **kwargs)
    else:
        ax.scatter(lons, lats, transform=ccrs.PlateCarree(), **kwargs)
    if title: ax.set_title(title)


def ax_plot(ax, lons, lats, title=None, **kwargs):
    """
    绘制线图 (路径)
    lons, lats: 1D 数组 (路径点)
    """
    ax.plot(lons, lats, transform=ccrs.PlateCarree(), **kwargs)
    if title: ax.set_title(title)


def ax_quiver(ax, lons, lats, u, v, title=None, **kwargs):
    """
    绘制风场
    lons, lats: 2D 数组 (grid)
    u, v: 2D 数组 (分量)
    """
    speed = np.sqrt(u**2 + v**2)
    Q = ax.quiver(lons, lats, u, v, speed,
                  transform=ccrs.PlateCarree(),
                  pivot='mid',
                  **kwargs)
    plt.quiverkey(Q, X=0.9, Y=1.05, U=10, label='10 m/s', labelpos='E', coordinates='axes')
    if title: ax.set_title(title)


def see_lines(arr_list, labels=None, figsize=(10, 5), title=None,
              xlabel=None, ylabel=None, colors=None, linestyles=None,
              markers=None, grid=True, savepath=None):
    """
    将多个 1D 数组绘制到同一个图上
    
    Args:
        arr_list: 1D 数组列表 (np.ndarray/torch.Tensor/xr.DataArray/list)
        labels: 每条线的标签列表，用于图例，默认使用 'Line 0', 'Line 1' ...
        figsize: 图像尺寸，默认 (10, 5)
        title: 图标题
        xlabel/ylabel: 坐标轴标签
        colors: 颜色列表，默认自动分配
        linestyles: 线型列表，默认均为实线 '-'
        markers: 标记样式列表，默认无
        grid: 是否显示网格，默认 True
        savepath: 保存路径，None 则不保存
    
    Raises:
        ValueError: 如果数组列表为空，或数组形状不一致，或有非1D数组
    
    Example:
        >>> import numpy as np
        >>> from ddsa_shared.gsj_plot import see_lines
        >>> arr_list = [np.random.randn(100).cumsum() for _ in range(3)]
        >>> see_lines(arr_list, labels=['A', 'B', 'C'], title='Multi-line Plot')
    """
    if not arr_list:
        raise ValueError("arr_list cannot be empty")
    
    # 转换所有输入为 numpy 数组，并检查是否为 1D
    processed = []
    for i, arr in enumerate(arr_list):
        # 处理 PyTorch Tensor
        if torch is not None and isinstance(arr, torch.Tensor):
            if arr.requires_grad:
                arr = arr.detach()
            arr = arr.cpu().numpy()
        # 处理 xarray DataArray
        elif hasattr(arr, 'values'):
            arr = arr.values
        # 列表/元组转 numpy
        elif isinstance(arr, (list, tuple)):
            arr = np.array(arr)
        
        arr = np.asarray(arr)
        
        # 检查是否为 1D
        if arr.ndim != 1:
            raise ValueError(f"Array at index {i} is not 1D, got shape {arr.shape}")
        
        processed.append(arr)
    
    # 检查所有数组长度是否一致
    expected_len = processed[0].shape[0]
    for i, arr in enumerate(processed):
        if arr.shape[0] != expected_len:
            raise ValueError(
                f"Shape mismatch: array at index 0 has length {expected_len}, "
                f"but array at index {i} has length {arr.shape[0]}"
            )
    
    # 设置默认标签
    n_lines = len(processed)
    if labels is None:
        labels = [f'Line {i}' for i in range(n_lines)]
    elif len(labels) != n_lines:
        raise ValueError(f"Number of labels ({len(labels)}) must match number of arrays ({n_lines})")
    
    # 设置默认线型和颜色
    if colors is None:
        colors = [None] * n_lines  # matplotlib 自动分配
    elif len(colors) != n_lines:
        raise ValueError(f"Number of colors ({len(colors)}) must match number of arrays ({n_lines})")
    
    if linestyles is None:
        linestyles = ['-'] * n_lines
    elif len(linestyles) != n_lines:
        raise ValueError(f"Number of linestyles ({len(linestyles)}) must match number of arrays ({n_lines})")
    
    if markers is None:
        markers = [None] * n_lines
    elif len(markers) != n_lines:
        raise ValueError(f"Number of markers ({len(markers)}) must match number of arrays ({n_lines})")
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制每条线
    x = np.arange(expected_len)
    for i, (arr, label, color, ls, marker) in enumerate(zip(processed, labels, colors, linestyles, markers)):
        ax.plot(x, arr, label=label, color=color, linestyle=ls, marker=marker, markevery=max(1, expected_len//20))
    
    # 设置标题和标签
    if title:
        ax.set_title(title, fontsize=12)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    
    # 图例和网格
    ax.legend(loc='best')
    if grid:
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存
    if savepath:
        os.makedirs(os.path.dirname(savepath) if os.path.dirname(savepath) else '.', 
                   exist_ok=True)
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f'Saved to {savepath}')
    
    plt.show()
    plt.close()


def dda3_to_chw(dda3):
    """
    将 dda3 (xarray DataArray) 转换为 CHW 格式的 numpy 数组，用于 see 函数绘制。
    
    输入: dda3 维度为 (B, var, plev, lat, lon) 或 (var, plev, lat, lon)
    输出: numpy array 维度为 (C, H, W)，其中 C = var * plev
    
    Example:
        >>> dda3 = dataset.getdda3(time)[0]  # (B=1, var, plev, lat, lon)
        >>> chw = dda3_to_chw(dda3)  # (var*plev, lat, lon)
        >>> see(chw, ncols=9, title='Generated Data')
    """
    import numpy as np
    
    # 转换为 numpy
    if isinstance(dda3, xr.DataArray):
        data = dda3.values
    else:
        data = np.asarray(dda3)
    
    # 处理 batch 维度 (B, var, plev, lat, lon) -> (var, plev, lat, lon)
    if data.ndim == 5:
        data = data[0]  # 取第一个 batch
    
    assert data.ndim == 4, f"Expected 4D data (var, plev, lat, lon), got {data.ndim}D"
    
    # reshape: (var, plev, lat, lon) -> (var*plev, lat, lon) = (C, H, W)
    n_var, n_plev, n_lat, n_lon = data.shape
    chw = data.reshape(n_var * n_plev, n_lat, n_lon)
    
    return chw


def see_spectral(
    *data_list,
    mode: str = 'global',
    d_km: float = 20.0,
    labels: list = None,
    normalize: bool = True,
    figsize: tuple = (10, 6),
    title: str = None,
    savepath: str = None,
    colors: list = None,
    linestyles: list = None,
    l_truncation_factor: float = 1.0,
    device: str = 'cpu',
):
    """
    绘制多个 2D 数组的功率谱曲线（区域或全球算法）。

    Args:
        *data_list: 不定数量的 2D 数组，支持 np.ndarray / torch.Tensor / xr.DataArray。
        mode: 算法选择，'region'（区域笛卡尔 PSD）、'global'（球谐 PSD）
            或 'zonal'（纬向 FFT PSD）。
        d_km: 仅 mode='region' 时有效，格点物理间距（km），默认 20.0。
        labels: 每条曲线的图例标签，默认 'Field 0', 'Field 1', ...。
        normalize: 是否对功率谱做总能量归一化（离散求和归一，使 sum(psd)=1），默认 True。
            归一化后不同量级的变量可公平比较相对高低频分布；
            注意：归一化后只能比较"形状"，不能比较绝对量级。
        figsize: 图像尺寸，默认 (10, 6)。
        title: 图标题，默认 None。
        savepath: 保存路径，None 则不保存。
        colors: 每条曲线的颜色列表，None 则自动分配。
        linestyles: 每条曲线的线型列表，None 则全部使用 '-'。
        l_truncation_factor: 仅 mode='global' 时有效，球谐截断系数，默认 1.0。
        device: 仅 mode='global' 时有效，'cpu' 或 'cuda'。

    Returns:
        None：直接展示图像（Jupyter 环境）。

    Raises:
        ValueError: 若 mode 不合法、输入不是 2D、或 data_list 为空。

    Example:
        >>> arr1 = np.random.randn(128, 128)
        >>> arr2 = np.random.randn(128, 128)
        >>> see_spectral(arr1, arr2, mode='region', d_km=25,
        ...              labels=['Model', 'Reference'], title='Power Spectrum')
    """

    if len(data_list) == 0:
        raise ValueError("至少需要传入一个 2D 数组。")

    mode = mode.lower()
    if mode not in ('region', 'global', 'zonal'):
        raise ValueError(f"mode 必须是 'region'、'global' 或 'zonal'，当前为 '{mode}'。")

    n = len(data_list)

    if labels is None:
        labels = [f'Field {i}' for i in range(n)]
    if colors is None:
        colors = [None] * n
    if linestyles is None:
        linestyles = ['-'] * n

    all_wavelength = []
    all_psd = []

    for i, data in enumerate(data_list):
        arr = to_nparray(data)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"第 {i} 个输入必须是 2D，当前形状为 {arr.shape}。")

        if mode == 'region':
            from .gsj_evaluation import lamda_psd_region
            wavelength, psd = lamda_psd_region(arr, d_km=d_km)
        elif mode == 'global':
            from .gsj_evaluation import lamda_psd_global
            wavelength, psd = lamda_psd_global(
                arr,
                device=device,
                l_truncation_factor=l_truncation_factor,
            )
        else:  # mode == 'zonal'
            # 沿经度方向做 FFT，计算纬向功率谱
            fft = np.fft.rfft(arr, axis=1)
            power = np.abs(fft)**2

            # 尝试从原始输入提取纬度坐标，做 cos(lat) 加权平均
            lat_vals = None
            if hasattr(data, 'coords'):
                if 'lat' in data.coords:
                    lat_vals = data.coords['lat'].values
                elif 'latitude' in data.coords:
                    lat_vals = data.coords['latitude'].values

            if lat_vals is not None:
                lat_rad = np.radians(lat_vals)
                weights = np.cos(lat_rad)
                weights = weights / weights.sum()
                power = np.average(power, axis=0, weights=weights)
            else:
                power = np.mean(power, axis=0)

            wavenumber = np.arange(len(power))
            # 排除零波数（平均场），避免波长无穷大
            power = power[1:]
            wavenumber = wavenumber[1:]
            # 地球周长（km）
            earth_circumference = 2 * np.pi * 6371.0
            wavelength = earth_circumference / wavenumber
            psd = power

        # 按波长降序排列（大波长在左，对应小波数在左）
        order = np.argsort(wavelength)[::-1]
        wavelength = wavelength[order]
        psd = psd[order]

        if normalize:
            # 离散求和归一化：使 sum(psd)=1
            # 适用于 region（rapsd 返回的环平均功率）和 global（球谐 P_l）两种离散谱
            # 归一化后曲线反映能量在各波长上的相对分布，便于跨量级变量比较高低频形状
            total_energy = psd.sum()
            if total_energy > 0:
                psd = psd / total_energy

        all_wavelength.append(wavelength)
        all_psd.append(psd)

    fig, ax = plt.subplots(figsize=figsize)

    for wavelength, psd, label, color, ls in zip(
        all_wavelength, all_psd, labels, colors, linestyles
    ):
        ax.plot(wavelength, psd, label=label, color=color, linestyle=ls, linewidth=1.5)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.invert_xaxis()

    ax.set_xlabel('Wavelength (km)', fontsize=12)
    ax.set_ylabel('Normalized Power (fractional)' if normalize else 'PSD', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, which='both', alpha=0.3, linestyle='--')

    if mode == 'region':
        mode_tag = 'Regional (Cartesian)'
    elif mode == 'global':
        mode_tag = 'Global (Spherical Harmonics)'
    else:
        mode_tag = 'Zonal (FFT)'
    ax.set_title(title if title else f'Power Spectral Density — {mode_tag}', fontsize=13)

    plt.tight_layout()

    if savepath:
        os.makedirs(
            os.path.dirname(savepath) if os.path.dirname(savepath) else '.',
            exist_ok=True,
        )
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f'Saved to {savepath}')

    plt.show()
    plt.close()
