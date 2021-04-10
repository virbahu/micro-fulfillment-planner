import numpy as np
from scipy.spatial.distance import cdist
def plan_mfc(demand_points, demands, n_mfc=3, capacity=500):
    n=len(demand_points); coords=np.array(demand_points)
    rng=np.random.default_rng(42)
    best_cost=float('inf'); best_assign=None; best_centers=None
    for _ in range(50):
        centers=coords[rng.choice(n,n_mfc,replace=False)]
        for _ in range(20):
            dists=cdist(coords,centers)
            assign=np.argmin(dists,axis=1)
            for k in range(n_mfc):
                mask=assign==k
                if mask.any():
                    w=np.array(demands)[mask]
                    centers[k]=np.average(coords[mask],axis=0,weights=w)
        dists=cdist(coords,centers)
        assign=np.argmin(dists,axis=1)
        cost=sum(dists[i,assign[i]]*demands[i] for i in range(n))
        if cost<best_cost: best_cost=cost; best_assign=assign.copy(); best_centers=centers.copy()
    return {"centers":best_centers.round(1).tolist(),"assignments":best_assign.tolist(),"total_transport_cost":round(best_cost,0)}
if __name__=="__main__":
    np.random.seed(42); pts=np.random.rand(20,2)*100; d=np.random.randint(10,50,20)
    r=plan_mfc(pts.tolist(),d.tolist()); print(f"Centers: {r['centers']}, Cost: {r['total_transport_cost']}")
