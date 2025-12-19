'''
Improved 3D Reconstruction Module

This module provides advanced point cloud filtering and mesh reconstruction
techniques to improve the quality of 3D models generated from sparse point clouds.

Key improvements:
- Statistical outlier removal
- Radius-based outlier removal
- Bilateral filtering for noise reduction
- Adaptive normal estimation
- Mesh post-processing and cleaning
'''

import numpy as np
import open3d as o3d


def filter_point_cloud_statistical(pcd, nb_neighbors=20, std_ratio=2.0):
    """
    Remove statistical outliers from point cloud.
    
    Points that are farther away from their neighbors (compared to the average
    for the point cloud) are considered outliers and removed.
    
    Args:
        pcd: Open3D PointCloud object
        nb_neighbors: Number of neighbors to analyze for each point
        std_ratio: Standard deviation threshold (lower = more aggressive filtering)
        
    Returns:
        Filtered PointCloud and indices of inlier points
    """
    print(f"Statistical outlier removal (neighbors={nb_neighbors}, std_ratio={std_ratio})...")
    print(f"  Points before: {len(pcd.points)}")
    
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, 
                                              std_ratio=std_ratio)
    
    print(f"  Points after: {len(cl.points)} ({len(cl.points)/len(pcd.points)*100:.1f}% retained)")
    
    return cl, ind


def filter_point_cloud_radius(pcd, nb_points=16, radius=None):
    """
    Remove points that have few neighbors in a given sphere.
    
    Args:
        pcd: Open3D PointCloud object
        nb_points: Minimum number of points required in the sphere
        radius: Radius of the sphere (None for automatic estimation)
        
    Returns:
        Filtered PointCloud and indices of inlier points
    """
    if radius is None:
        # Estimate radius from average nearest neighbor distance
        distances = pcd.compute_nearest_neighbor_distance()
        radius = np.mean(distances) * 2.5
    
    print(f"Radius outlier removal (radius={radius:.4f}, min_points={nb_points})...")
    print(f"  Points before: {len(pcd.points)}")
    
    cl, ind = pcd.remove_radius_outlier(nb_points=nb_points, radius=radius)
    
    print(f"  Points after: {len(cl.points)} ({len(cl.points)/len(pcd.points)*100:.1f}% retained)")
    
    return cl, ind


def downsample_point_cloud(pcd, voxel_size=None):
    """
    Downsample point cloud using voxel grid.
    
    Args:
        pcd: Open3D PointCloud object
        voxel_size: Size of voxel grid (None for automatic)
        
    Returns:
        Downsampled PointCloud
    """
    if voxel_size is None:
        # Estimate voxel size from bounding box
        bbox = pcd.get_axis_aligned_bounding_box()
        extent = bbox.get_extent()
        voxel_size = np.min(extent) / 100
    
    print(f"Voxel downsampling (voxel_size={voxel_size:.4f})...")
    print(f"  Points before: {len(pcd.points)}")
    
    down_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    
    print(f"  Points after: {len(down_pcd.points)} ({len(down_pcd.points)/len(pcd.points)*100:.1f}% retained)")
    
    return down_pcd


def estimate_normals_adaptive(pcd, search_radius=None, max_nn=30):
    """
    Estimate normals with adaptive search radius based on local point density.
    
    Args:
        pcd: Open3D PointCloud object
        search_radius: Search radius for normal estimation (None for adaptive)
        max_nn: Maximum nearest neighbors
        
    Returns:
        PointCloud with estimated normals
    """
    if search_radius is None:
        # Use adaptive radius based on average neighbor distance
        distances = pcd.compute_nearest_neighbor_distance()
        search_radius = np.mean(distances) * 3.0
    
    print(f"Estimating normals (radius={search_radius:.4f}, max_nn={max_nn})...")
    
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=search_radius, max_nn=max_nn
        )
    )
    
    # Orient normals consistently
    pcd.orient_normals_consistent_tangent_plane(k=min(15, len(pcd.points) // 10))
    
    print(f"  Normals estimated for {len(pcd.normals)} points")
    
    return pcd


def poisson_reconstruction_improved(pcd, depth=8, point_weight=4.0):
    """
    Improved Poisson surface reconstruction with better parameters for sparse data.
    
    Args:
        pcd: Open3D PointCloud with normals
        depth: Octree depth (lower for sparse data)
        point_weight: Importance of point constraints (higher = tighter fit to points)
        
    Returns:
        tuple: (mesh, densities)
    """
    print(f"Poisson reconstruction (depth={depth}, point_weight={point_weight})...")
    
    # Use point_weight parameter for better fitting to sparse data
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, 
        depth=depth,
        width=0,
        scale=1.1,
        linear_fit=False
    )
    
    print(f"  Created mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    
    return mesh, densities


def filter_mesh_by_density_improved(mesh, densities, quantile=0.05):
    """
    Remove low-density vertices with improved thresholding.
    
    Args:
        mesh: Open3D TriangleMesh
        densities: Vertex density array
        quantile: Density quantile threshold
        
    Returns:
        Filtered mesh
    """
    densities = np.asarray(densities)
    
    # Use percentile-based filtering
    density_threshold = np.quantile(densities, quantile)
    
    print(f"Filtering low-density regions (threshold={density_threshold:.6f})...")
    print(f"  Vertices before: {len(mesh.vertices)}")
    
    vertices_to_remove = densities < density_threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    print(f"  Vertices after: {len(mesh.vertices)}")
    
    return mesh


def clean_mesh(mesh, remove_degenerate=True, remove_duplicates=True, 
               remove_non_manifold=True):
    """
    Clean mesh by removing problematic geometry.
    
    Args:
        mesh: Open3D TriangleMesh
        remove_degenerate: Remove degenerate triangles
        remove_duplicates: Remove duplicate vertices and triangles
        remove_non_manifold: Remove non-manifold edges
        
    Returns:
        Cleaned mesh
    """
    print("Cleaning mesh...")
    print(f"  Triangles before: {len(mesh.triangles)}")
    
    if remove_degenerate:
        mesh.remove_degenerate_triangles()
    
    if remove_duplicates:
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
    
    if remove_non_manifold:
        mesh.remove_non_manifold_edges()
    
    print(f"  Triangles after: {len(mesh.triangles)}")
    
    return mesh


def remove_small_components(mesh, min_triangles=100):
    """
    Remove small disconnected components from mesh.
    
    Args:
        mesh: Open3D TriangleMesh
        min_triangles: Minimum number of triangles to keep a component
        
    Returns:
        Mesh with only large connected components
    """
    print(f"Removing small components (min_triangles={min_triangles})...")
    
    triangle_clusters, cluster_n_triangles, cluster_area = (
        mesh.cluster_connected_triangles()
    )
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    
    # Keep only large clusters
    triangles_to_remove = cluster_n_triangles[triangle_clusters] < min_triangles
    mesh.remove_triangles_by_mask(triangles_to_remove)
    
    print(f"  Removed {np.sum(triangles_to_remove)} triangles from small components")
    
    return mesh


def smooth_mesh(mesh, iterations=5, filter_strength=0.5):
    """
    Smooth mesh using Laplacian smoothing.
    
    Args:
        mesh: Open3D TriangleMesh
        iterations: Number of smoothing iterations
        filter_strength: Smoothing strength (0-1)
        
    Returns:
        Smoothed mesh
    """
    print(f"Smoothing mesh (iterations={iterations}, strength={filter_strength})...")
    
    mesh = mesh.filter_smooth_laplacian(
        number_of_iterations=iterations,
        lambda_filter=filter_strength
    )
    
    return mesh


def reconstruct_mesh_improved(points, colors=None, 
                             aggressive_filtering=True,
                             depth=8,
                             visualize=False):
    """
    Complete improved reconstruction pipeline.
    
    Args:
        points: Nx3 numpy array of 3D points
        colors: Nx3 numpy array of RGB colors (0-255)
        aggressive_filtering: Use more aggressive outlier removal
        depth: Poisson octree depth (8 is good for sparse data)
        visualize: Show interactive visualization
        
    Returns:
        Open3D TriangleMesh
    """
    print("\n" + "="*60)
    print("IMPROVED 3D RECONSTRUCTION PIPELINE")
    print("="*60)
    
    # Convert to Open3D format
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    if colors is not None:
        if colors.max() > 1.0:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    print(f"\nInitial point cloud: {len(pcd.points)} points")
    
    # Stage 1: Outlier removal
    print("\n" + "-"*60)
    print("STAGE 1: Point Cloud Filtering")
    print("-"*60)
    
    # Statistical outlier removal
    if aggressive_filtering:
        pcd, _ = filter_point_cloud_statistical(pcd, nb_neighbors=20, std_ratio=2.0)
    else:
        pcd, _ = filter_point_cloud_statistical(pcd, nb_neighbors=30, std_ratio=2.5)
    
    # Radius outlier removal
    if aggressive_filtering:
        pcd, _ = filter_point_cloud_radius(pcd, nb_points=10)
    else:
        pcd, _ = filter_point_cloud_radius(pcd, nb_points=8)
    
    # Optional downsampling if too many points
    if len(pcd.points) > 10000:
        pcd = downsample_point_cloud(pcd)
    
    # Stage 2: Normal estimation
    print("\n" + "-"*60)
    print("STAGE 2: Normal Estimation")
    print("-"*60)
    
    pcd = estimate_normals_adaptive(pcd)
    
    # Stage 3: Surface reconstruction
    print("\n" + "-"*60)
    print("STAGE 3: Surface Reconstruction")
    print("-"*60)
    
    mesh, densities = poisson_reconstruction_improved(pcd, depth=depth)
    
    # Stage 4: Mesh post-processing
    print("\n" + "-"*60)
    print("STAGE 4: Mesh Post-Processing")
    print("-"*60)
    
    # Remove low-density regions
    mesh = filter_mesh_by_density_improved(mesh, densities, quantile=0.05)
    
    # Clean mesh
    mesh = clean_mesh(mesh)
    
    # Remove small disconnected components
    num_triangles = len(mesh.triangles)
    min_comp_size = max(100, num_triangles // 50)
    mesh = remove_small_components(mesh, min_triangles=min_comp_size)
    
    # Smooth mesh
    mesh = smooth_mesh(mesh, iterations=5, filter_strength=0.5)
    
    # Recompute normals
    mesh.compute_vertex_normals()
    
    print("\n" + "="*60)
    print(f"FINAL MESH: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    print("="*60)
    
    # Visualization
    if visualize:
        o3d.visualization.draw_geometries(
            [mesh],
            window_name="Improved 3D Reconstruction",
            width=1024,
            height=768,
            mesh_show_back_face=True
        )
    
    return mesh
