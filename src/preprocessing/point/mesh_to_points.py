import argparse
import os

import numpy as np
import pandas as pd
import trimesh


def convert_stl_to_point_cloud(stl_file, output_csv):
    try:
        mesh = trimesh.load_mesh(stl_file)
        point_cloud_data = np.hstack((mesh.vertices, mesh.vertex_normals))
        df = pd.DataFrame(point_cloud_data, columns=['x', 'y', 'z', 'normal_x', 'normal_y', 'normal_z'])
        df.to_csv(output_csv, index=False)
        print(f"{stl_file} -> {output_csv} ({len(mesh.vertices)} points)")
        return True
    except Exception as e:
        print(f"Error processing {stl_file}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='STL to point cloud CSV')
    parser.add_argument('-i', '--input_file', required=True, help='input STL')
    parser.add_argument('-o', '--output_file', required=True, help='output CSV')
    args = parser.parse_args()
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    convert_stl_to_point_cloud(args.input_file, args.output_file)


if __name__ == "__main__":
    main()
