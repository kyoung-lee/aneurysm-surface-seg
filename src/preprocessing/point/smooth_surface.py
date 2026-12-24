import argparse
import os

import trimesh


def clean_mesh(mesh, threshold=1000):
    try:
        components = mesh.split(only_watertight=False)
        print(f"Found {len(components)} components")
        cleaned_components = [c for c in components if len(c.faces) >= threshold]
        print(f"Keeping {len(cleaned_components)} components with at least {threshold} faces")
        if cleaned_components:
            return trimesh.util.concatenate(cleaned_components)
        components_sorted = sorted(components, key=lambda m: len(m.faces), reverse=True)
        print("Warning: no component meets the threshold, keeping the largest")
        return components_sorted[0]
    except Exception as e:
        print(f"Error during cleaning: {str(e)}")
        return mesh


def process_stl(input_path, output_path, threshold=1000):
    try:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        mesh = trimesh.load_mesh(input_path)
        print(f"Loaded mesh with {len(mesh.faces)} faces")
        processed_mesh = clean_mesh(mesh.copy(), threshold)
        print(f"After cleaning: {len(processed_mesh.faces)} faces")
        trimesh.smoothing.filter_mut_dif_laplacian(processed_mesh, lamb=0.1, iterations=100)
        processed_mesh.export(output_path)
        print(f"Processed: {input_path} -> {output_path}")
        return True
    except Exception as e:
        print(f"Error processing {input_path}: {str(e)}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="STL smoothing and cleaning")
    parser.add_argument('-i', '--input', type=str, required=True, help="input STL")
    parser.add_argument('-o', '--output', type=str, required=True, help="output STL")
    parser.add_argument('-t', '--threshold', type=int, default=1000, help="minimum faces per component")
    args = parser.parse_args()
    process_stl(args.input, args.output, threshold=args.threshold)
