import argparse
import glob
import heapq
import json
import os
import time
from collections import deque

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial.distance import pdist
from tqdm import tqdm


class AneurysmPointCloudSampling:
    def __init__(self, input_file, output_dir, patient_name, distance_limitation=20, k_neighbors=10,
                 size_threshold=10.0, dist_large=15.0, dist_small=10.0):
        self.input_file = input_file
        self.output_dir = output_dir
        self.patient_name = patient_name
        self.distance_limitation = distance_limitation
        self.k_neighbors = k_neighbors
        self.size_threshold = size_threshold
        self.dist_large = dist_large
        self.dist_small = dist_small
        os.makedirs(os.path.join(output_dir, 'fragments'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'mappings'), exist_ok=True)
        self._load_point_cloud()

    def get_aneurysm_size(self, component):
        pts = self.vertices[component]
        if len(pts) < 2:
            return 0.0
        return float(np.max(pdist(pts, metric='euclidean')))

    def get_distance_for_size(self, size_mm):
        return self.dist_large if size_mm >= self.size_threshold else self.dist_small

    def _load_point_cloud(self):
        start_time = time.time()
        df = pd.read_csv(self.input_file, sep=r'\s+')
        self.global_ids = df['Global_ID'].values if 'Global_ID' in df.columns else np.arange(len(df))
        self.labels = df['label'].values if 'label' in df.columns else np.zeros(len(df))
        if 'x' in df.columns:
            points = df[['x', 'y', 'z']].values.astype(np.float64)
        else:
            points = df.iloc[:, 1:4].values.astype(np.float64)
        if 'normal_x' in df.columns:
            normals = df[['normal_x', 'normal_y', 'normal_z']].values.astype(np.float64)
        elif 'nx' in df.columns:
            normals = df[['nx', 'ny', 'nz']].values.astype(np.float64)
        else:
            normals = np.zeros((len(points), 3), dtype=np.float64)
        self.vertices = points
        self.normals = normals

        self.pcd = o3d.geometry.PointCloud()
        self.pcd.points = o3d.utility.Vector3dVector(self.vertices)
        self.pcd.normals = o3d.utility.Vector3dVector(self.normals)
        self.kdtree = o3d.geometry.KDTreeFlann(self.pcd)

        self.adjacency_list = [[] for _ in range(len(self.vertices))]
        for i in tqdm(range(len(self.vertices)), desc='k-NN graph', leave=False):
            k, idx, _ = self.kdtree.search_knn_vector_3d(self.vertices[i], self.k_neighbors + 1)
            self.adjacency_list[i] = list(idx[1:]) if k > 1 else []
        print(f"  {self.patient_name}: {len(self.vertices):,} points, aneurysm {int(np.sum(self.labels == 1)):,}, "
              f"vessel {int(np.sum(self.labels == 0)):,} ({time.time() - start_time:.1f} s)")

    def find_aneurysm_components(self):
        aneurysm_indices = np.where(self.labels == 1)[0]
        aneurysm_set = set(aneurysm_indices.tolist())
        visited = set()
        components = []
        for start in aneurysm_indices:
            if start in visited:
                continue
            component = []
            queue = deque([start])
            visited.add(start)
            while queue:
                curr = queue.popleft()
                component.append(curr)
                for nb in self.adjacency_list[curr]:
                    if nb not in visited and nb in aneurysm_set:
                        visited.add(nb)
                        queue.append(nb)
            components.append(component)
        print(f"  {len(components)} aneurysm component(s)")
        return components

    def get_representative_point(self, component):
        centroid = self.vertices[component].mean(axis=0)
        _, idx, _ = self.kdtree.search_knn_vector_3d(centroid, 1)
        return idx[0]

    def find_geodesic_neighbors(self, start_idx, max_dist=None):
        if max_dist is None:
            max_dist = self.distance_limitation
        # Dijkstra
        distances = {start_idx: 0}
        visited = set()
        heap = [(0, start_idx)]
        while heap:
            curr_dist, curr_idx = heapq.heappop(heap)
            if curr_idx in visited:
                continue
            if curr_dist > max_dist:
                break
            visited.add(curr_idx)
            for nb in self.adjacency_list[curr_idx]:
                if nb in visited:
                    continue
                dist = curr_dist + np.linalg.norm(self.vertices[curr_idx] - self.vertices[nb])
                if dist > max_dist:
                    continue
                if nb not in distances or dist < distances[nb]:
                    distances[nb] = dist
                    heapq.heappush(heap, (dist, nb))
        return list(visited), distances

    def save_fragment(self, neighbors, aneurysm_idx):
        fname = f"{self.patient_name}_fragment_{aneurysm_idx:02d}"
        with open(os.path.join(self.output_dir, 'fragments', f"{fname}.txt"), 'w') as f:
            f.write("Global_ID x y z normal_x normal_y normal_z label\n")
            for idx in neighbors:
                v, n = self.vertices[idx], self.normals[idx]
                f.write(f"{int(self.global_ids[idx])} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                        f"{n[0]:.6f} {n[1]:.6f} {n[2]:.6f} {int(self.labels[idx])}\n")
        print(f"  saved {fname}.txt ({len(neighbors):,} points)")
        return fname

    def process(self):
        components = self.find_aneurysm_components()
        fragment_infos = []
        for i, component in enumerate(components):
            size_mm = self.get_aneurysm_size(component)
            max_dist = self.get_distance_for_size(size_mm)
            rep_idx = self.get_representative_point(component)
            neighbors, _ = self.find_geodesic_neighbors(rep_idx, max_dist=max_dist)
            if len(neighbors) < 10:
                print(f"  aneurysm {i:02d}: only {len(neighbors)} points, skipped")
                continue
            fname = self.save_fragment(neighbors, i)
            mapping = {
                'fragment_id': fname,
                'patient_name': self.patient_name,
                'aneurysm_index': i,
                'aneurysm_max_pdist_mm': round(float(size_mm), 4),
                'distance_limit_used': float(max_dist),
                'aneurysm_component': [int(x) for x in component],
                'representative_idx': int(rep_idx),
                'representative_coord': self.vertices[rep_idx].tolist(),
                'neighbor_count': len(neighbors),
                'aneurysm_count': int(np.sum(self.labels[neighbors] == 1)),
                'vessel_count': int(np.sum(self.labels[neighbors] == 0)),
                'global_ids': [int(self.global_ids[idx]) for idx in neighbors],
            }
            with open(os.path.join(self.output_dir, 'mappings', f"{fname}_mapping.json"), 'w') as f:
                json.dump(mapping, f, indent=2)
            fragment_infos.append(mapping)
        return fragment_infos


def run_batch(input_dir, output_dir, distance_limitation=20, k_neighbors=10,
              size_threshold=10.0, dist_large=15.0, dist_small=10.0):
    os.makedirs(output_dir, exist_ok=True)
    txt_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    summary = {'size_threshold_mm': size_threshold, 'dist_large_mm': dist_large, 'dist_small_mm': dist_small,
               'k_neighbors': k_neighbors, 'patients': []}
    for i, txt_file in enumerate(txt_files):
        patient_name = os.path.splitext(os.path.basename(txt_file))[0]
        print(f"[{i + 1}/{len(txt_files)}] {patient_name}")
        try:
            sampler = AneurysmPointCloudSampling(txt_file, output_dir, patient_name,
                                                 distance_limitation=distance_limitation, k_neighbors=k_neighbors,
                                                 size_threshold=size_threshold, dist_large=dist_large,
                                                 dist_small=dist_small)
            infos = sampler.process()
            summary['patients'].append({'patient_name': patient_name, 'num_fragments': len(infos),
                                        'fragments': [f['fragment_id'] for f in infos]})
        except Exception as e:
            print(f"  error: {e}")
            summary['patients'].append({'patient_name': patient_name, 'error': str(e)})
    with open(os.path.join(output_dir, 'global_mapping.json'), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description='Aneurysm-centred fragment extraction')
    p.add_argument('-i', '--input_dir', required=True, help='prepare_labels.py output')
    p.add_argument('-o', '--output_dir', required=True)
    p.add_argument('--k_neighbors', type=int, default=10)
    p.add_argument('--size_threshold', type=float, default=10.0, help='mm')
    p.add_argument('--dist_large', type=float, default=15.0, help='radius (mm) for aneurysms >= size_threshold')
    p.add_argument('--dist_small', type=float, default=10.0, help='radius (mm) for smaller aneurysms')
    a = p.parse_args()
    run_batch(a.input_dir, a.output_dir, k_neighbors=a.k_neighbors, size_threshold=a.size_threshold,
              dist_large=a.dist_large, dist_small=a.dist_small)
