import rasterio
from rasterio.warp import transform

x_pixel = 71.65309
y_pixel = 3371.45557

with rasterio.open("map.tif") as src:
    transform_affine = src.transform
    src_crs = src.crs

  
    x_map, y_map = rasterio.transform.xy(
        transform_affine,
        y_pixel,
        x_pixel
    )

   
    lon, lat = transform(
        src_crs,
        "EPSG:4326",
        [x_map],
        [y_map]
    )

print("Latitude:", lat[0])
print("Longitude:", lon[0])