import xarray as xr
import pandas as pd
import xsdba
import os


IMERG_PATH = r"/scratch/network/al5098/Diffusion-Precipitation/dataset/imerg_2011.nc"
MSWEP_PATH = r"/scratch/network/al5098/Diffusion-Precipitation/dataset/mswep_2011.nc"
SAVE_PATH = r"/scratch/network/al5098/Diffusion-Precipitation/dataset/"


with xr.open_dataset(IMERG_PATH) as ds_imerg:
    with xr.open_dataset(MSWEP_PATH) as ds_mswep:
        t_start = ds_imerg.time.to_index()[0]
        time = pd.date_range(
            start=t_start,
            periods=ds_imerg.sizes["time"],
            freq="30min"
        )
        ds_imerg = ds_imerg.assign_coords(time=time)
        precip_imerg_3h = ds_imerg.precip.resample(time="3h").sum()
        precip_imerg_3h = precip_imerg_3h.sel(time=ds_mswep.time)
        precip_imerg_3h = precip_imerg_3h.assign_coords(
            lon=ds_mswep.lon,
            lat=ds_mswep.lat
        )
        precip_mswep = ds_mswep.precip.interpolate_na(
            dim="time", method="linear")

        qm = xsdba.adjustment.QuantileDeltaMapping.train(
            precip_imerg_3h,
            precip_mswep,
            nquantiles=100,
            group="time.month"
        )

        mswep_mapped = qm.adjust(precip_mswep).clip(min=0)

        ds_out = mswep_mapped.to_dataset(name="precip")
        ds_out["precip"].attrs.update(ds_mswep["precip"].attrs)
        ds_out = ds_out.transpose("time", "lat", "lon")

        ds_out.to_netcdf(os.path.join(SAVE_PATH, "mswep_qm.nc"))
