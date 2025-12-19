import cv2
import glob

from camera import calibrate_camera, load_K, save_camera_props
from image import process_img_folder
from helpers import plot_img
from cloud import save_point_cloud, plot_point_cloud, plot_point_cloud_colorless
from mesh import reconstruct_mesh_from_points, save_mesh

#! 1. calibrate and store camera parameters
print("-" * 60)
# note: take a few pictures of the OpenCV chessboard with source camera
# this only has to be done if no parameters are saved, 
# since the parameters will be saved upon first calibration
# calibrate_camera()

#! 2. calculate and store camera positions from Turntable properties
print("\n" + "-" * 60)
print("Calculating and Storing Camera Properties")
# note: settings taken from physical turntable setup.
# this function will only need to be called once, it is saved after calculation

num_cameras = 18  # number of sequential images
degree = 20       # degree of rotation between images
distance = 175    # based on the turntable setup
height = 0        # based on the turntable setup
# save_camera_props(num_cameras, degree, distance, height)

#! 3. process a folder of images
print("\n" + "-" * 60)
print("Processing Images into Point Cloud")

folder = "imgs" # where the source images are stored
loop = True     # True iff images are taken in a loop 
cloud_pts, cloud_rgb = process_img_folder(folder, loop)

#! 4. save and store the results
print("\n" + "-" * 60)
print("Saving Point Cloud")
save_point_cloud(cloud_pts, cloud_rgb, "prinplup")
# plot_point_cloud(cloud_pts, cloud_rgb)

#! 5. reconstruct 3D mesh from point cloud using IMPROVED pipeline
print("\n" + "-" * 60)
print("Reconstructing 3D Mesh with Improved Pipeline")

from reconstruction_improved import reconstruct_mesh_improved, smooth_mesh
from mesh import save_mesh

# Use improved reconstruction with filtering and post-processing
print("\nMethod: Improved Poisson Reconstruction")
print("This includes: outlier removal, filtering, adaptive normals, and mesh cleaning")

improved_mesh = reconstruct_mesh_improved(
    cloud_pts,
    cloud_rgb,
    aggressive_filtering=True,  # Use aggressive filtering for better quality
    depth=8,  # Lower depth works better for sparse point clouds
    visualize=False  # Set to True to see interactive 3D view
)

# Save improved mesh in multiple formats
save_mesh(improved_mesh, "output/prinplup_improved.obj")
save_mesh(improved_mesh, "output/prinplup_improved.stl")
save_mesh(improved_mesh, "output/prinplup_improved.ply")

print("\n" + "-" * 60)
print("✓ Complete! Check the 'output' folder for:")
print("  - Point cloud: prinplup.ply")
print("  - Improved mesh: prinplup_improved.obj/.stl/.ply")
print("\nThe improved mesh should have:")
print("  ✓ Removed outliers and noise")
print("  ✓ Smooth surfaces")
print("  ✓ Better object shape")
print("  ✓ No floating artifacts")

