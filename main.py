import math
import random
import time
import sys

# ==============================================================================
# ALGORITHM: Fisher-Metric Density Clustering (FMDC)
# DESCRIPTION: A physics-inspired clustering engine.
#              Data points treat local density as a gravitational field.
#              They minimize 'Informational Potential' by merging.
# ==============================================================================

class DataNode:
    def __init__(self, id, x, y, weight=1.0):
        self.id = id
        self.x = x
        self.y = y
        self.weight = weight  # Represents Information Density
        self.active = True    # Node is currently a centroid candidate

class DensityClusterer:
    def __init__(self, width=60, height=20, n_samples=30):
        self.width = width
        self.height = height
        self.nodes = []
        self.interaction_strength = 0.5
        self.merge_radius = 2.0
        
        # Initialize random data distribution
        for i in range(n_samples):
            px = random.uniform(2, width-2)
            py = random.uniform(2, height-2)
            self.nodes.append(DataNode(i, px, py))

    def compute_gradients(self):
        """
        Calculates the 'Density Gradient' for each node.
        Nodes move toward areas of higher data density (Fisher Information minimization).
        """
        gradients = {} 
        
        for n1 in self.nodes:
            if not n1.active: continue
            
            grad_x, grad_y = 0.0, 0.0
            
            for n2 in self.nodes:
                if n1.id == n2.id or not n2.active: continue
                
                dx = n2.x - n1.x
                dy = n2.y - n1.y
                dist_sq = dx*dx + dy*dy
                dist = math.sqrt(dist_sq)
                
                # Smoothing parameter
                if dist < 0.5: dist = 0.5
                
                # INVERSE SQUARE LAW (Derived from Fisher-Rao Metric)
                magnitude = (self.interaction_strength * n1.weight * n2.weight) / dist_sq
                
                grad_x += magnitude * (dx / dist)
                grad_y += magnitude * (dy / dist)
                
            gradients[n1.id] = (grad_x, grad_y)
        
        return gradients

    def step(self):
        gradients = self.compute_gradients()
        active_count = 0
        
        for n in self.nodes:
            if not n.active: continue
            active_count += 1
            
            # 1. UPDATE POSITION (Geodesic Flow)
            if n.id in gradients:
                gx, gy = gradients[n.id]
                n.x += gx
                n.y += gy
            
            # 2. MERGE LOGIC (Renormalization Step)
            for other in self.nodes:
                if n.id != other.id and other.active:
                    dist = math.sqrt((n.x - other.x)**2 + (n.y - other.y)**2)
                    
                    if dist < self.merge_radius:
                        # Agglomerate weights
                        n.weight += other.weight
                        
                        # Move centroid to weighted average
                        ratio = other.weight / n.weight
                        n.x += (other.x - n.x) * ratio
                        n.y += (other.y - n.y) * ratio
                        
                        other.active = False 
                        
        return active_count

    def visualize(self, epoch):
        # ASCII Render Buffer
        grid = [[' ' for _ in range(self.width)] for _ in range(self.height)]
        
        for n in self.nodes:
            if not n.active: continue
            
            ix = int(n.x)
            iy = int(n.y)
            
            if 0 <= ix < self.width and 0 <= iy < self.height:
                char = '.'
                if n.weight > 1.5: char = 'o'
                if n.weight > 4.0: char = 'O'
                if n.weight > 8.0: char = '@'
                grid[iy][ix] = char

        print("\n" * 50) # Clear screen
        print(f"--- EPOCH {epoch} ---")
        print("+" + "-" * self.width + "+")
        for row in grid:
            print("|" + "".join(row) + "|")
        print("+" + "-" * self.width + "+")
        
        active = sum(1 for n in self.nodes if n.active)
        print(f"Active Clusters: {active} | Optimization: Converging...")

# MAIN EXECUTION
if __name__ == "__main__":
    engine = DensityClusterer(width=60, height=15, n_samples=30)
    print(">>> INITIALIZING FISHER-METRIC CLUSTERING <<<")
    time.sleep(1)

    max_epochs = 100
    for epoch in range(max_epochs):
        remaining_clusters = engine.step()
        engine.visualize(epoch)
        
        if remaining_clusters <= 1:
            print("\n>>> CONVERGENCE REACHED: Global Centroid Found <<<")
            break
            
        time.sleep(0.1)

    print("\n" + "="*40)
    print("Simulation Complete.")
    input("Press ENTER to exit...")
