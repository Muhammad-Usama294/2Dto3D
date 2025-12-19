'''
3D Mesh Reconstruction

This module provides functions to convert point clouds into 3D meshes
using surface reconstruction algorithms from Open3D.

Supports:
    - Poisson Surface Reconstruction (smooth, watertight meshes)
    - Ball Pivoting Algorithm (detail-preserving meshes)
'''

import numpy as np
import open3d as o3d


def numpy_to_o3d_pointcloud(points, colors=None):
    """
    Convert numpy arrays to Open3D PointCloud object.
    
    Args:
        points: Nx3 numpy array of point coordinates
        colors: Nx3 numpy array of RGB colors (0-255 range)
        
    Returns:
        Open3D PointCloud object
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    if colors is not None:
        # Normalize colors to 0-1 range if needed
        if colors.max() > 1.0:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    return pcd


def estimate_normals(pcd, radius=None, max_nn=30):
    """
    Estimate normals for a point cloud.
    
    Args:
        pcd: Open3D PointCloud object
        radius: Search radius for normal estimation (None for adaptive)
        max_nn: Maximum nearest neighbors to consider
        
    Returns:
        PointCloud with estimated normals
    """
    if radius is None:
        # Estimate radius based on average nearest neighbor distance
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.1, max_nn=max_nn
            )
        )
    else:
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius, max_nn=max_nn
            )
        )
    
    # Orient normals consistently
    pcd.orient_normals_consistent_tangent_plane(k=15)
    
    return pcd


def poisson_reconstruction(pcd, depth=9, width=0, scale=1.1, linear_fit=False):
    """
    Perform Poisson surface reconstruction on a point cloud.
    
    This method creates smooth, watertight meshes. Higher depth values
    create more detailed meshes but take longer to compute.
    
    Args:
        pcd: Open3D PointCloud object with normals
        depth: Octree depth (default 9). Higher = more detail. Range: 5-12
        width: Target width of finest level octree cells (0 for auto)
        scale: Ratio between cube and bounding box (default 1.1)
        linear_fit: Use linear interpolation for smoother results
        
    Returns:
        tuple: (mesh, densities) - TriangleMesh and vertex density array
    """
    print(f"Running Poisson surface reconstruction (depth={depth})...")
    
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, width=width, scale=scale, linear_fit=linear_fit
    )
    
    print(f"Created mesh with {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
    
    return mesh, densities


def filter_mesh_by_density(mesh, densities, quantile=0.01):
    """
    Remove low-density vertices from mesh (removes artifacts).
    
    Args:
        mesh: Open3D TriangleMesh
        densities: Vertex density array from Poisson reconstruction
        quantile: Remove vertices below this density quantile (0-1)
        
    Returns:
        Filtered TriangleMesh
    """
    densities = np.asarray(densities)
    density_threshold = np.quantile(densities, quantile)
    
    vertices_to_remove = densities < density_threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    print(f"Removed low-density vertices (threshold={density_threshold:.6f})")
    
    return mesh


def ball_pivoting_reconstruction(pcd, radii=None):
    """
    Perform Ball Pivoting Algorithm surface reconstruction.
    
    This method preserves fine details but may create holes in the mesh.
    Works by "rolling" balls of various radii over the point cloud.
    
    Args:
        pcd: Open3D PointCloud object with normals
        radii: List of ball radii to use (None for automatic estimation)
        
    Returns:
        TriangleMesh
    """
    if radii is None:
        # Estimate radii based on point cloud scale
        distances = pcd.compute_nearest_neighbor_distance()
        avg_dist = np.mean(distances)
        radii = [avg_dist, avg_dist * 2, avg_dist * 4]
    
    print(f"Running Ball Pivoting reconstruction with radii: {radii}...")
    
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii)
    )
    
    print(f"Created mesh with {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
    
    return mesh


def save_mesh(mesh, filename, file_format='auto'):
    """
    Save mesh to file in various formats.
    
    Args:
        mesh: Open3D TriangleMesh
        filename: Output file path (extension determines format if auto)
        file_format: File format ('ply', 'obj', 'stl', or 'auto')
        
    Returns:
        bool: True if successful
    """
    success = o3d.io.write_triangle_mesh(filename, mesh)
    
    if success:
        print(f"Saved mesh to: {filename}")
    else:
        print(f"Failed to save mesh to: {filename}")
    
    return success


def visualize_mesh(mesh, point_cloud=None, window_name="3D Mesh"):
    """
    Visualize mesh and optionally the original point cloud.
    
    Args:
        mesh: Open3D TriangleMesh
        point_cloud: Optional Open3D PointCloud to display alongside mesh
        window_name: Window title
    """
    geometries = [mesh]
    
    if point_cloud is not None:
        geometries.append(point_cloud)
    
    o3d.visualization.draw_geometries(
        geometries,
        window_name=window_name,
        width=1024,
        height=768
    )


def reconstruct_mesh_from_points(points, colors=None, method='poisson', 
                                  depth=9, filter_density=True, visualize=False):
    """
    Complete pipeline: Convert point cloud to mesh.
    
    Args:
        points: Nx3 numpy array of point coordinates
        colors: Nx3 numpy array of RGB colors (optional)
        method: 'poisson' or 'ball_pivoting'
        depth: Octree depth for Poisson (ignored for ball pivoting)
        filter_density: Remove low-density vertices (Poisson only)
        visualize: Show interactive 3D visualization
        
    Returns:
        Open3D TriangleMesh
    """
    # Convert to Open3D format
    pcd = numpy_to_o3d_pointcloud(points, colors)
    
    # Estimate normals
    pcd = estimate_normals(pcd)
    
    # Perform reconstruction
    if method.lower() == 'poisson':
        mesh, densities = poisson_reconstruction(pcd, depth=depth)
        
        if filter_density:
            mesh = filter_mesh_by_density(mesh, densities, quantile=0.01)
    
    elif method.lower() == 'ball_pivoting':
        mesh = ball_pivoting_reconstruction(pcd)
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'poisson' or 'ball_pivoting'")
    
    # Compute vertex normals for better rendering
    mesh.compute_vertex_normals()
    
    # Visualize if requested
    if visualize:
        visualize_mesh(mesh, pcd)
    
    return mesh
