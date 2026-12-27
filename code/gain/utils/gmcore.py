''' 放驱动gmcore的函数 '''
import logging
import subprocess

from typing import Literal
import pandas as pd 
import sys
import os
from shlex import quote
from pathlib import Path


logger = logging.getLogger(__name__)


def mod(param, value, file):
    """Set one scalar Fortran-namelist assignment without pulling ML runtime."""
    lines = Path(file).read_text().splitlines()
    if isinstance(value, bool):
        rendered = ".true." if value else ".false."
    elif isinstance(value, str):
        rendered = f'"{value}"'
    else:
        rendered = str(value)
    Path(file).write_text(
        chr(10).join(
            f"    {param} = {rendered}"
            if param in line and "=" in line
            and line.strip().split("=", 1)[0].strip() == param
            else line
            for line in lines
        ) + chr(10)
    )


def run_command(command, cwd=None, stdout=1, stderr=1):
    """Run a helper, timing only the blocking native GMCORE launcher."""
    def invoke():
        subprocess.run(
            command,
            stdout=None if stdout == 1 else subprocess.DEVNULL,
            stderr=None if stderr == 1 else subprocess.DEVNULL,
            check=True,
            shell=True,
            text=True,
            cwd=cwd,
        )

    # Workspace preparation, input conversion and archive work use other
    # commands; only the generated native MPI launcher is in this boundary.
    if command == "./run.sh":
        from utils.experiment_runtime.timing import record_stage

        native_workdir = Path(cwd or os.getcwd()).resolve()
        with record_stage(
            native_workdir / "runtime_timing.jsonl",
            "gmcore_native_execution",
            native_command=command,
            member_workdir=str(native_workdir),
            mpi_ranks=int(os.environ.get("GMCORE_NPROC", "1")),
            timing_scope="blocking run.sh including MPI startup and solve; excludes conversion, workspace preparation, and archive",
            gmcore_internal_time_cost="diagnostic only; not added to this duration",
        ):
            invoke()
    else:
        invoke()
    return True


def mod_plev_hPa(plev_list, file):
    '''
    专门用于修改 GMCORE namelist 中的 output_plev_hPa 多行参数。
    
    Args:
        plev_list: 气压层列表，单位hPa，如 [1000, 975, 950, ...]
        file: namelist 文件路径
    '''
    lines = open(file).readlines()
    plev_str = ', '.join(map(str, plev_list))
    
    with open(file, 'w') as f:
        i = 0
        while i < len(lines):
            line = lines[i]
            # 检查是否是 output_plev_hPa 的开始行
            if 'output_plev_hPa' in line and '=' in line:
                # 写入新的一行（合并所有值到一行）
                f.write(f'    output_plev_hPa = {plev_str}\n')
                # 跳过原来的续行（以空格或数字开头的行）
                i += 1
                while i < len(lines):
                    stripped = lines[i].strip()
                    # 检查是否是续行（纯数字、逗号、空格组成）
                    if stripped and all(c.isdigit() or c in ', \t' for c in stripped):
                        i += 1
                    else:
                        break
            else:
                f.write(line)
                i += 1 

def resolve_gmcore_assets(environment=None, require_helper=False):
    """Resolve the same required assets for preflight and workspace setup."""
    environment = os.environ if environment is None else environment
    root = Path(environment["GMCORE_ROOT"])
    driver = Path(environment.get("GMCORE_BIN", root / "build/gmcore_driver.exe"))
    namelist = Path(environment["GMCORE_NAMELIST"])
    etopo = Path(environment["GMCORE_ETOPO"])
    mpi_launcher = Path(
        environment.get("GMCORE_MPIEXEC", root / "prebuilt_mpi/bin/mpiexec.hydra")
    )
    abi_setup = Path(environment.get("GMCORE_PREBUILT_ENV", root / "prebuilt_env.sh"))
    get_era5 = next(
        (path for path in (root / "tools/get_era5.py", root / "runtime/get_era5.py")
         if path.is_file()), None,
    )
    assets = {
        "GMCORE_BIN": driver, "GMCORE_NAMELIST": namelist,
        "GMCORE_ETOPO": etopo, "GMCORE_MPIEXEC": mpi_launcher,
        "GMCORE_PREBUILT_ENV": abi_setup,
    }
    for name, path in assets.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} does not exist: {path}")
    if require_helper and get_era5 is None:
        raise FileNotFoundError(f"GMCORE get_era5.py missing in tools/ or runtime/: {root}")
    return {**assets, "get_era5": get_era5}


def prepare_gmcore_workspace(workdir: Path, require_helper=False) -> None:
    root = Path(os.environ["GMCORE_ROOT"])
    assets = resolve_gmcore_assets(require_helper=require_helper)
    driver = assets["GMCORE_BIN"]
    namelist = assets["GMCORE_NAMELIST"]
    etopo = assets["GMCORE_ETOPO"]
    mpi_launcher = assets["GMCORE_MPIEXEC"]
    abi_setup = assets["GMCORE_PREBUILT_ENV"]
    get_era5 = assets["get_era5"]
    workdir = Path(workdir)
    for source in root.glob("*.sh"):
        # run.sh is generated for this member, never a shared writable asset.
        if source.name == "run.sh":
            continue
        target = workdir / source.name
        if target.is_symlink():
            if target.resolve() == source.resolve():
                continue
            raise RuntimeError(
                f"GMCORE workspace link points to a different source: {target}"
            )
        if target.exists():
            raise RuntimeError(
                f"GMCORE workspace asset exists and is not a symlink: {target}"
            )
        target.symlink_to(source)
    for source, target in (
        (driver, workdir / "gmcore_driver.exe"),
        (etopo, workdir / etopo.name),
    ):
        if source is None:
            continue
        target.unlink(missing_ok=True)
        target.symlink_to(source)
    if get_era5 is not None:
        target = workdir / "get_era5.py"
        target.unlink(missing_ok=True)
        target.symlink_to(get_era5)
    rendered_namelist = namelist.read_text().replace("/work", str(workdir))
    rendered_namelist = chr(10).join(
        line for line in rendered_namelist.splitlines()
        if not line.strip().startswith("bkg_era5_phs_case")
    ) + chr(10)
    (workdir / "namelist").write_text(rendered_namelist)
    launcher = workdir / "run.sh"
    if launcher.is_symlink():
        if launcher.resolve() != (root / "run.sh").resolve():
            raise RuntimeError(f"GMCORE generated launcher has an unowned symlink: {launcher}")
        # Repair only the old workspace link; preserve its external target.
        launcher.unlink()
    command = (
        f"exec {quote(str(mpi_launcher))} -n "
        + chr(36) + "{GMCORE_NPROC:-1} ./gmcore_driver.exe ./namelist"
        + " > gmcore.log 2>&1"
    )
    launcher.write_text(chr(10).join((
        "#!/usr/bin/env bash", "set -euo pipefail",
        f"source {quote(str(abi_setup))}",
        "ulimit -s unlimited",
        'export I_MPI_FABRICS="${I_MPI_FABRICS:-shm}"',
        'export FI_PROVIDER="${FI_PROVIDER:-shm}"',
        "for var in $(compgen -v SLURM_); do unset \"$var\"; done",
        command, "",
    )))
    launcher.chmod(0o755)


def run_gmcore( 
        workdir,
        init_time:pd.Timestamp,
        run_hours:pd.Timedelta,
        bkg_era5_phs_case = 0 ,
        prepare_regrid_gz = False,
        ptop = 8000,
        output_plev_hPa = None
        ):
    '''
    Args:
        bkg_era5_phs_case:
            - 0: zs-high_res_terrain  phs-vitp
            - 1: zs-vitp  phs-era5
            - 2: zs-era5  phs-era5
            - 3: zs-era5  phs-vitp
        output_plev_hPa: 输出气压层列表，单位hPa，如 [1000, 975, 950, ...]。
                        默认为None，表示不修改namelist中的设置。
    '''
    prepare_gmcore_workspace(Path(workdir), require_helper=True)


    bkg_name = f'{init_time.strftime("%Y%m%d%H")}.era5.nc'
    case_name = f'{init_time.strftime("%Y%m%d%H")}'

    if not (workdir / bkg_name).exists():
        logger.warning(f'{bkg_name} not exists, trying to copy from source files')

        if not (workdir/f'era5_{init_time.strftime("%Y%m%d%H")}.nc').exists():
            if not get_era5.exists():
                raise FileNotFoundError(
                    "GMCORE get_era5.py is required only when the initial "
                    "ERA5 file is absent"
                )
            logger.warning(f'Source file  era5_{init_time.strftime("%Y%m%d%H")} not exists')
            run_command(f'nohup python get_era5.py -t {init_time.strftime("%Y%m%d%H")} --res 1p0 > get_era5.log 2>&1 &', cwd=workdir)
            logger.warning(f'Downloading {bkg_name} background, code stopd ,please check get_era5.log for more information')
            sys.exit(1)
        else:
            run_command(f'cp {workdir}/era5_{init_time.strftime("%Y%m%d%H")}.nc {workdir/bkg_name}', cwd=workdir)
            logger.warning(f'Copying {bkg_name} background from source files')
    
    mod('run_hours', int(run_hours.total_seconds() // 3600), file= workdir/'namelist')
    mod('bkg_file', bkg_name,file= workdir/'namelist')
    mod('case_name', case_name,file= workdir/'namelist')
    mod('prepare_regrid_gz', prepare_regrid_gz, file= workdir/'namelist')
    mod('ptop', ptop, file=workdir/'namelist')
    if bkg_era5_phs_case is not None:
        mod('bkg_era5_phs_case', bkg_era5_phs_case,file= workdir/'namelist')
    if output_plev_hPa is not None:
        mod_plev_hPa(output_plev_hPa, file=workdir/'namelist')
    run_command('./run.sh', cwd=workdir, stdout=0, stderr=0)




def prepare_gmcore_time_safe_background(workdir, bkg_name):
    """Preserve fields/time while making the CF origin readable by GMCORE.

    GMCORE reads only the third whitespace token of CF time units. A separate
    nonmidnight origin hour is lost; move it into the numeric coordinate on a
    private input copy. Original analysis files remain unchanged.
    """
    import shutil
    import numpy as np
    from netCDF4 import Dataset, num2date, date2num

    source = Path(workdir) / bkg_name
    with Dataset(source) as ds:
        name = 'time' if 'time' in ds.variables else 'valid_time'
        coord = ds.variables[name]
        units = coord.units
        calendar = getattr(coord, 'calendar', 'standard')
        parts = units.split()
        if len(parts) < 3 or parts[1] != 'since':
            raise ValueError('unsupported GMCORE CF time units')
        origin = num2date(0, units, calendar)
        token_origin = num2date(0, parts[0] + ' since ' + parts[2], calendar)
        if origin == token_origin:
            return bkg_name
        dates = num2date(coord[:], units, calendar)
        safe_units = f'seconds since {origin.year:04d}-{origin.month:02d}-{origin.day:02d} 00:00:00'
        values = np.asarray(date2num(dates, safe_units, calendar), dtype=np.float64)
        dtype = coord.dtype
        cast = values.astype(dtype)
        if not np.array_equal(values, cast.astype(np.float64)):
            raise ValueError('CF time cannot be represented without precision loss')
    target = source.with_name(source.stem + '.gmcore_time.nc')
    if target.exists():
        raise FileExistsError('refuse to overwrite an existing GMCORE input copy')
    shutil.copy2(source, target)
    # Only this private copy is mutable; staged/archived analyses remain read-only.
    target.chmod(target.stat().st_mode | 0o200)
    with Dataset(target, 'r+') as ds:
        ds.variables[name][:] = cast
        ds.variables[name].units = safe_units
    logger.info('GMCORE time origin canonicalized on input copy: %s', target)
    return str(target.relative_to(Path(workdir)))



def run_gmcore2( 
        workdir,
        bkg_name, 
        case_name,
        run_hours,
        output_plev_hPa = None,
        output_h0 = False,
        ):
    '''
    
    run_gmcore, 默认读取从oper的era5开始， 积分得到oper的h2
    
    Args:
        workdir: Path or str, 工作目录，GMCore将在此目录下运行
        bkg_name: str, 背景场文件名（相对于workdir的路径或绝对路径）
                  文件应为ERA5格式的NetCDF文件
        run_hours: int or pd.Timedelta, 预报时长（小时）
                   如果是pd.Timedelta，将自动提取小时数
        output_plev_hPa: 输出气压层列表，单位hPa，如 [1000, 975, 950, ...]。
                         默认为None，表示不修改namelist中的设置。
        output_h0: 是否同时写出原生 H0，用于同一有效时次的完整等压面
                   背景诊断；默认关闭以保持既有调用的输出约定。
    
    Returns:
        None
    
    Side Effects:
        - 在工作目录下创建符号链接（gmcore_driver.exe、*.sh、ETOPO1_Ice_g_gmt4.grd、namelist、get_era5.py）
        - 修改namelist文件中的参数（run_hours, bkg_name, case_name, prepare_regrid_gz, ptop, bkg_era5_phs_case）
        - 运行GMCore预报，生成输出文件
    
    Example:
        >>> run_gmcore2(
        ...     workdir='/path/to/work',
        ...     bkg_name='2024010100.era5.nc',
        ...     case_name='2024010100',
        ...     run_hours=24
        ... )
    '''
    bkg_name = prepare_gmcore_time_safe_background(workdir, bkg_name)
    prepare_gmcore_workspace(Path(workdir))

    if not (workdir / bkg_name).exists():
        logger.warning(f'{bkg_name} not exists, trying to copy from source files')
    if isinstance(run_hours, pd.Timedelta):
        mod('run_hours', int(run_hours.total_seconds() // 3600), file= workdir/'namelist')
    else:
        mod('run_hours', run_hours, file= workdir/'namelist')
    mod('bkg_file', bkg_name,file= workdir/'namelist')
    mod('case_name', case_name,file= workdir/'namelist')
    mod('prepare_regrid_gz', False , file= workdir/'namelist')
    mod('ptop', 8000, file=workdir/'namelist')
    mod('output_h0', output_h0, file=workdir/'namelist')
    if output_plev_hPa is not None:
        mod_plev_hPa(output_plev_hPa, file=workdir/'namelist')
    run_command('./run.sh', cwd=workdir, stdout=0, stderr=0)
