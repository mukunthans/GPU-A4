#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <climits>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <chrono>
#include <unordered_map>
#include <set>
#include <queue>

using namespace std;

#define INF LLONG_MAX
#define BLOCK_SIZE 256
#define TIME_LIMIT_SECONDS 590

struct EvacuationLocation {
    long long city_id;
    long long prime_count;
    long long elderly_count;
};

struct CityInfo {
    int id;
    int population_prime;
    int population_elderly;
    int total_population() const { return population_prime + population_elderly; }
};

struct ShelterInfo {
    int location;
    int capacity_remaining;
};

struct RoadInfo {
    int destination;
    int distance;
    int capacity;
};

class ExecutionTimer {
    chrono::time_point<chrono::high_resolution_clock> start_time;
    int limit_seconds;
    bool limit_hit;
public:
    ExecutionTimer(int seconds) : limit_seconds(seconds), limit_hit(false) {
        start_time = chrono::high_resolution_clock::now();
    }
    bool checkTimeExceeded() {
        auto now = chrono::high_resolution_clock::now();
        auto elapsed = chrono::duration_cast<chrono::seconds>(now - start_time).count();
        if (elapsed >= limit_seconds) {
            limit_hit = true;
            return true;
        }
        return false;
    }
    bool isTimeLimitHit() const { return limit_hit; }
};

__global__ void initKernel(int n, long long* distances, int* predecessors, bool* processed) {
    unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n) {
        distances[idx] = INF;
        predecessors[idx] = -1;
        processed[idx] = false;
    }
}

__global__ void findMinimumVertex(int n, long long* distances, bool* processed,
                                  long long* block_mins, int* block_indices) {
    __shared__ long long s_distances[BLOCK_SIZE];
    __shared__ int s_indices[BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    s_distances[tid] = INF;
    s_indices[tid] = -1;
    if (idx < n && !processed[idx]) {
        s_distances[tid] = distances[idx];
        s_indices[tid] = idx;
    }
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_distances[tid + stride] < s_distances[tid]) {
                s_distances[tid] = s_distances[tid + stride];
                s_indices[tid] = s_indices[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_mins[blockIdx.x] = s_distances[0];
        block_indices[blockIdx.x] = s_indices[0];
    }
}

__global__ void relaxEdgesKernel(int n, int* edge_starts, int* edge_ends, int* edge_weights,
                                 long long* distances, int* predecessors, bool* processed, int current) {
    if (blockIdx.x * blockDim.x + threadIdx.x == 0) {
        processed[current] = true;
        int start = edge_starts[current];
        int end = edge_starts[current + 1];
        for (int e = start; e < end; e++) {
            int neighbor = edge_ends[e];
            int weight = edge_weights[e];
            long long potential = distances[current] + weight;
            if (potential < distances[neighbor]) {
                distances[neighbor] = potential;
                predecessors[neighbor] = current;
            }
        }
    }
}

class ShortestPathFinder {
    ExecutionTimer* timer;
    int num_vertices;
    thrust::host_vector<int> h_edge_starts, h_edge_ends, h_edge_weights;
    thrust::device_vector<int> d_edge_starts, d_edge_ends, d_edge_weights;
public:
    ShortestPathFinder(ExecutionTimer* t, int vertices) : timer(t), num_vertices(vertices) {
        h_edge_starts.resize(vertices + 1, 0);
    }

    // Prepares the graph structure for shortest path calculations
    void prepareGraph(const vector<vector<RoadInfo>>& roads) {
        h_edge_starts[0] = 0;
        for (int i = 0; i < num_vertices; i++) {
            h_edge_starts[i + 1] = h_edge_starts[i] + roads[i].size();
            for (const auto& road : roads[i]) {
                h_edge_ends.push_back(road.destination);
                h_edge_weights.push_back(road.distance);
            }
        }
        d_edge_starts = h_edge_starts;
        d_edge_ends = h_edge_ends;
        d_edge_weights = h_edge_weights;
    }

    // Finds shortest paths from source using Dijkstra's algorithm
    bool findShortestPaths(int source, vector<long long>& distances, vector<int>& predecessors) {
        if (timer->checkTimeExceeded()) return false;
        thrust::device_vector<long long> d_distances(num_vertices);
        thrust::device_vector<int> d_predecessors(num_vertices);
        thrust::device_vector<bool> d_processed(num_vertices);
        int blocks = (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE;
        initKernel<<<blocks, BLOCK_SIZE>>>(
            num_vertices,
            thrust::raw_pointer_cast(d_distances.data()),
            thrust::raw_pointer_cast(d_predecessors.data()),
            thrust::raw_pointer_cast(d_processed.data())
        );
        cudaDeviceSynchronize();
        d_distances[source] = 0;
        thrust::device_vector<long long> d_min_distances(blocks);
        thrust::device_vector<int> d_min_indices(blocks);
        int max_iterations = min(500, num_vertices);
        int iter = 0;
        while (iter < max_iterations) {
            if (timer->checkTimeExceeded()) break;
            findMinimumVertex<<<blocks, BLOCK_SIZE>>>(
                num_vertices,
                thrust::raw_pointer_cast(d_distances.data()),
                thrust::raw_pointer_cast(d_processed.data()),
                thrust::raw_pointer_cast(d_min_distances.data()),
                thrust::raw_pointer_cast(d_min_indices.data())
            );
            cudaDeviceSynchronize();
            thrust::host_vector<long long> h_min_distances = d_min_distances;
            thrust::host_vector<int> h_min_indices = d_min_indices;
            int min_idx = -1;
            long long min_dist = INF;
            for (int i = 0; i < blocks; i++) {
                if (h_min_indices[i] != -1 && h_min_distances[i] < min_dist) {
                    min_dist = h_min_distances[i];
                    min_idx = h_min_indices[i];
                }
            }
            if (min_idx == -1 || min_dist == INF) break;
            relaxEdgesKernel<<<1, 1>>>(
                num_vertices,
                thrust::raw_pointer_cast(d_edge_starts.data()),
                thrust::raw_pointer_cast(d_edge_ends.data()),
                thrust::raw_pointer_cast(d_edge_weights.data()),
                thrust::raw_pointer_cast(d_distances.data()),
                thrust::raw_pointer_cast(d_predecessors.data()),
                thrust::raw_pointer_cast(d_processed.data()),
                min_idx
            );
            cudaDeviceSynchronize();
            iter++;
            if (iter % 10 == 0 && timer->checkTimeExceeded()) break;
        }
        thrust::copy(d_distances.begin(), d_distances.end(), distances.begin());
        thrust::copy(d_predecessors.begin(), d_predecessors.end(), predecessors.begin());
        return true;
    }
};

// Constructs a path from start to end using predecessors array
void constructPath(int start, int end, const vector<int>& predecessors, vector<int>& result) {
    result.clear();
    if (predecessors[end] == -1 && start != end) {
        return;
    }
    for (int at = end; at != -1; at = predecessors[at]) {
        result.push_back(at);
        if (at == start) break;
    }
    reverse(result.begin(), result.end());
}

// Checks if a road exists between two cities
bool roadExists(int from, int to, const vector<vector<RoadInfo>>& network) {
    for (const auto& road : network[from]) {
        if (road.destination == to) {
            return true;
        }
    }
    return false;
}

// Calculates total distance along a path
long long calculatePathDistance(const vector<int>& path, const vector<vector<RoadInfo>>& network) {
    long long distance = 0;
    for (size_t i = 0; i < path.size() - 1; i++) {
        int from = path[i];
        int to = path[i + 1];
        bool found = false;
        for (const auto& road : network[from]) {
            if (road.destination == to) {
                distance += road.distance;
                found = true;
                break;
            }
        }
        if (!found) {
            return INF;
        }
    }
    return distance;
}

// Calculates shortest distance between two cities
long long calculateDistance(int from, int to, const vector<vector<RoadInfo>>& network) {
    int n = network.size();
    vector<long long> dist(n, INF);
    dist[from] = 0;
    
    priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<pair<long long, int>>> pq;
    pq.push({0, from});
    
    while (!pq.empty()) {
        long long d = pq.top().first;
        int u = pq.top().second;
        pq.pop();
        
        if (u == to) return d;
        if (d > dist[u]) continue;
        
        for (const auto& road : network[u]) {
            int v = road.destination;
            long long weight = road.distance;
            
            if (dist[u] + weight < dist[v]) {
                dist[v] = dist[u] + weight;
                pq.push({dist[v], v});
            }
        }
    }
    return dist[to];
}

// Validates if a path is connected by roads
bool validatePath(const vector<int>& path, const vector<vector<RoadInfo>>& network) {
    for (size_t i = 0; i < path.size() - 1; i++) {
        if (!roadExists(path[i], path[i + 1], network)) {
            return false;
        }
    }
    return true;
}

// Validates if elderly can travel the path within their max distance
bool validateElderlyPath(const vector<int>& path, const vector<vector<RoadInfo>>& network, int max_distance) {
    long long cumulative_distance = 0;
    for (size_t i = 0; i < path.size() - 1; i++) {
        int from = path[i];
        int to = path[i + 1];
        long long segment_distance = INF;
        for (const auto& road : network[from]) {
            if (road.destination == to) {
                segment_distance = road.distance;
                break;
            }
        }
        if (segment_distance == INF) return false;
        cumulative_distance += segment_distance;
        if (cumulative_distance > max_distance) {
            return false;
        }
    }
    return true;
}

class EvacuationManager {
    ExecutionTimer* timer;
    int city_count;
    int elderly_max_distance;
    vector<vector<RoadInfo>> network;
    vector<ShelterInfo> shelters;
    vector<CityInfo> cities;
    vector<vector<int>> evacuation_paths;
    vector<vector<EvacuationLocation>> evacuation_drops;
    int total_evacuees_saved;
    unordered_map<int, int> shelter_index_map;
public:
    EvacuationManager(ExecutionTimer* t, int cities_count, int elderly_distance)
        : timer(t), city_count(cities_count), elderly_max_distance(elderly_distance), total_evacuees_saved(0) {
        network.resize(city_count);
    }
    void setElderlyMaxDistance(int d) { elderly_max_distance = d; }
    void addRoad(int from, int to, int length, int capacity) {
        network[from].push_back({to, length, capacity});
        network[to].push_back({from, length, capacity});
    }
    void addShelter(int location, int capacity) {
        shelter_index_map[location] = shelters.size();
        shelters.push_back({location, capacity});
    }
    void addCity(int id, int prime_population, int elderly_population) {
        cities.push_back({id, prime_population, elderly_population});
    }

    // Finds the farthest city elderly can reach from start along a path
    int findFarthestReachableCity(int start, const vector<int>& path, int max_distance) {
        long long cumulative_distance = 0;
        int farthest = start;
        for (size_t i = 0; i < path.size() - 1; i++) {
            int from = path[i];
            int to = path[i + 1];
            long long segment_distance = 0;
            for (const auto& road : network[from]) {
                if (road.destination == to) {
                    segment_distance = road.distance;
                    break;
                }
            }
            if (cumulative_distance + segment_distance > max_distance) {
                return farthest;
            }
            cumulative_distance += segment_distance;
            farthest = to;
        }
        return farthest;
    }

    // Assigns elderly population to shelters or drop points
    void assignElderly(int city_index, vector<long long>& distances, const vector<int>& predecessors) {
        CityInfo& city = cities[city_index];
        int remaining = city.population_elderly;
        vector<pair<int, long long>> available_shelters;
        
        for (auto& shelter : shelters) {
            if (distances[shelter.location] <= elderly_max_distance && shelter.capacity_remaining > 0) {
                vector<int> path_to_shelter;
                constructPath(city.id, shelter.location, predecessors, path_to_shelter);
                long long actual_distance = calculatePathDistance(path_to_shelter, network);
                if (actual_distance <= elderly_max_distance) {
                    available_shelters.push_back({shelter.location, actual_distance});
                }
            }
        }
        
        sort(available_shelters.begin(), available_shelters.end(),
            [](const pair<int, long long>& a, const pair<int, long long>& b) { 
                return a.second < b.second; 
            });
        
        for (auto& p : available_shelters) {
            if (timer->checkTimeExceeded() || remaining == 0) break;
            int loc = p.first;
            for (auto& shelter : shelters) {
                if (shelter.location == loc) {
                    int assigned = min(remaining, shelter.capacity_remaining);
                    if (assigned > 0) {
                        evacuation_drops[city_index].push_back({loc, 0, assigned});
                        shelter.capacity_remaining -= assigned;
                        remaining -= assigned;
                        total_evacuees_saved += assigned;
                    }
                    break;
                }
            }
        }
        
        if (remaining > 0) {
            int nearest_shelter = -1;
            long long min_distance = INF;
            for (auto& shelter : shelters) {
                if (distances[shelter.location] < min_distance) {
                    min_distance = distances[shelter.location];
                    nearest_shelter = shelter.location;
                }
            }
            
            if (nearest_shelter != -1) {
                vector<int> path_to_shelter;
                constructPath(city.id, nearest_shelter, predecessors, path_to_shelter);
                int farthest_city = findFarthestReachableCity(city.id, path_to_shelter, elderly_max_distance);
                
                if (farthest_city != city.id) {
                    evacuation_drops[city_index].push_back({farthest_city, 0, remaining});
                    if (shelter_index_map.find(farthest_city) != shelter_index_map.end()) {
                        int shelter_idx = shelter_index_map[farthest_city];
                        int can_save = min(remaining, shelters[shelter_idx].capacity_remaining);
                        shelters[shelter_idx].capacity_remaining -= can_save;
                        total_evacuees_saved += can_save;
                    }
                } else {
                    evacuation_drops[city_index].push_back({city.id, 0, remaining});
                }
            } else {
                evacuation_drops[city_index].push_back({city.id, 0, remaining});
            }
        }
    }

    // Assigns prime-age population to shelters
    void assignPrime(int city_index, vector<long long>& distances) {
        CityInfo& city = cities[city_index];
        int remaining = city.population_prime;
        vector<pair<int, long long>> available_shelters;
        
        for (auto& shelter : shelters) {
            if (distances[shelter.location] != INF && shelter.capacity_remaining > 0) {
                available_shelters.push_back({shelter.location, distances[shelter.location]});
            }
        }
        
        sort(available_shelters.begin(), available_shelters.end(),
            [](const pair<int, long long>& a, const pair<int, long long>& b) { 
                return a.second < b.second; 
            });
        
        for (auto& p : available_shelters) {
            if (timer->checkTimeExceeded() || remaining == 0) break;
            int loc = p.first;
            for (auto& shelter : shelters) {
                if (shelter.location == loc) {
                    int assigned = min(remaining, shelter.capacity_remaining);
                    if (assigned > 0) {
                        evacuation_drops[city_index].push_back({loc, assigned, 0});
                        shelter.capacity_remaining -= assigned;
                        remaining -= assigned;
                        total_evacuees_saved += assigned;
                    }
                    break;
                }
            }
        }
        
        if (remaining > 0) {
            evacuation_drops[city_index].push_back({city.id, remaining, 0});
        }
    }

    // Builds evacuation path visiting all drop locations
    void buildEvacuationPath(int city_index, const vector<long long>& distances, const vector<int>& predecessors) {
        if (evacuation_drops[city_index].empty()) {
            evacuation_paths[city_index].push_back(cities[city_index].id);
            return;
        }
        
        set<int> drop_locations;
        for (const auto& drop : evacuation_drops[city_index]) {
            drop_locations.insert(drop.city_id);
        }
        
        int origin = cities[city_index].id;
        evacuation_paths[city_index].push_back(origin);
        drop_locations.erase(origin);
        
        vector<pair<int, long long>> sorted_locations;
        for (int loc : drop_locations) {
            sorted_locations.push_back({loc, distances[loc]});
        }
        sort(sorted_locations.begin(), sorted_locations.end(),
            [](const pair<int, long long>& a, const pair<int, long long>& b) {
                return a.second < b.second;
            });
        
        int current = origin;
        for (const auto& loc_pair : sorted_locations) {
            int target = loc_pair.first;
            if (distances[target] == INF) continue;
            
            vector<int> segment;
            constructPath(current, target, predecessors, segment);
            
            if (segment.size() <= 1 || !validatePath(segment, network)) {
                ShortestPathFinder pathfinder(timer, city_count);
                pathfinder.prepareGraph(network);
                vector<long long> segment_distances(city_count);
                vector<int> segment_predecessors(city_count);
                
                if (pathfinder.findShortestPaths(current, segment_distances, segment_predecessors)) {
                    constructPath(current, target, segment_predecessors, segment);
                    if (segment.size() <= 1 || !validatePath(segment, network)) {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            
            for (size_t i = 1; i < segment.size(); i++) {
                evacuation_paths[city_index].push_back(segment[i]);
            }
            current = target;
        }
        
        bool valid_for_elderly = true;
        for (const auto& drop : evacuation_drops[city_index]) {
            if (drop.elderly_count > 0 && drop.city_id != origin) {
                auto it = find(evacuation_paths[city_index].begin(), evacuation_paths[city_index].end(), drop.city_id);
                if (it != evacuation_paths[city_index].end()) {
                    vector<int> subpath(evacuation_paths[city_index].begin(), it + 1);
                    long long distance = calculatePathDistance(subpath, network);
                    if (distance > elderly_max_distance) {
                        valid_for_elderly = false;
                        break;
                    }
                }
            }
        }
        
        if (!valid_for_elderly) {
            evacuation_drops[city_index].clear();
            evacuation_paths[city_index].clear();
            evacuation_paths[city_index].push_back(origin);
            evacuation_drops[city_index].push_back({origin, cities[city_index].population_prime, cities[city_index].population_elderly});
        }
    }

    // Coordinates the evacuation process for all cities
    bool evacuateCities() {
        vector<int> city_order(cities.size());
        for (size_t i = 0; i < cities.size(); i++) city_order[i] = i;
        
        sort(city_order.begin(), city_order.end(), [this](int a, int b) {
            return cities[a].total_population() > cities[b].total_population();
        });
        
        evacuation_paths.resize(cities.size());
        evacuation_drops.resize(cities.size());
        
        ShortestPathFinder pathfinder(timer, city_count);
        pathfinder.prepareGraph(network);
        
        for (int idx : city_order) {
            if (timer->checkTimeExceeded()) return false;
            
            CityInfo& city = cities[idx];
            vector<long long> distances(city_count);
            vector<int> predecessors(city_count);
            
            if (!pathfinder.findShortestPaths(city.id, distances, predecessors)) {
                evacuation_paths[idx].push_back(city.id);
                continue;
            }
            
            assignElderly(idx, distances, predecessors);
            assignPrime(idx, distances);
            buildEvacuationPath(idx, distances, predecessors);
            
            if (!validatePath(evacuation_paths[idx], network)) {
                evacuation_paths[idx].clear();
                evacuation_paths[idx].push_back(city.id);
                evacuation_drops[idx].clear();
                evacuation_drops[idx].push_back({city.id, city.population_prime, city.population_elderly});
            }
        }
        return true;
    }
    
    // Retrieves results for output
    void getResults(long long*& sizes, long long**& paths, long long*& drop_counts, long long***& drop_details) {
        sizes = new long long[cities.size()];
        paths = new long long*[cities.size()];
        drop_counts = new long long[cities.size()];
        drop_details = new long long**[cities.size()];
        
        for (size_t i = 0; i < cities.size(); i++) {
            sizes[i] = evacuation_paths[i].size();
            paths[i] = new long long[sizes[i]];
            for (size_t j = 0; j < evacuation_paths[i].size(); j++) {
                paths[i][j] = evacuation_paths[i][j];
            }
            
            drop_counts[i] = evacuation_drops[i].size();
            drop_details[i] = new long long*[drop_counts[i]];
            for (size_t j = 0; j < evacuation_drops[i].size(); j++) {
                drop_details[i][j] = new long long[3];
                drop_details[i][j][0] = evacuation_drops[i][j].city_id;
                drop_details[i][j][1] = evacuation_drops[i][j].prime_count;
                drop_details[i][j][2] = evacuation_drops[i][j].elderly_count;
            }
        }
    }
    
    int getTotalEvacueesSaved() const {
        return total_evacuees_saved;
    }
};

int main(int argc, char *argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <input_file> <output_file>\n";
        return 1;
    }

    ifstream infile(argv[1]);
    if (!infile) {
        cerr << "Error: Cannot open file " << argv[1] << "\n";
        return 1;
    }

    int num_cities, num_roads, num_shelters, num_populated_cities, max_distance_elderly;
    infile >> num_cities >> num_roads;

    vector<vector<RoadInfo>> roads(num_cities);
    for (int i = 0; i < num_roads; i++) {
        int u, v, length, capacity;
        infile >> u >> v >> length >> capacity;
        roads[u].push_back({v, length, capacity});
        roads[v].push_back({u, length, capacity});
    }

    infile >> num_shelters;
    vector<ShelterInfo> shelters(num_shelters);
    for (int i = 0; i < num_shelters; i++) {
        int loc, cap;
        infile >> loc >> cap;
        shelters[i] = {loc, cap};
    }

    infile >> num_populated_cities;
    vector<CityInfo> cities(num_populated_cities);
    for (int i = 0; i < num_populated_cities; i++) {
        int id, prime, elderly;
        infile >> id >> prime >> elderly;
        cities[i] = {id, prime, elderly};
    }

    infile >> max_distance_elderly;
    infile.close();

    ExecutionTimer timer(TIME_LIMIT_SECONDS);
    EvacuationManager manager(&timer, num_cities, max_distance_elderly);

    for (int u = 0; u < num_cities; ++u) {
        for (const auto& road : roads[u]) {
            if (u < road.destination) {
                manager.addRoad(u, road.destination, road.distance, road.capacity);
            }
        }
    }

    for (const auto& shelter : shelters) {
        manager.addShelter(shelter.location, shelter.capacity_remaining);
    }
    
    for (const auto& city : cities) {
        manager.addCity(city.id, city.population_prime, city.population_elderly);
    }
    
    manager.setElderlyMaxDistance(max_distance_elderly);

    long long *path_size = nullptr;
    long long **paths = nullptr;
    long long *num_drops = nullptr;
    long long ***drops = nullptr;

    manager.evacuateCities();
    manager.getResults(path_size, paths, num_drops, drops);

    ofstream outfile(argv[2]);
    if (!outfile) {
        cerr << "Error: Cannot open file " << argv[2] << "\n";
        return 1;
    }

    for (int i = 0; i < num_populated_cities; i++) {
        long long currentPathSize = path_size[i];
        for (long long j = 0; j < currentPathSize; j++) {
            outfile << paths[i][j] << " ";
        }
        outfile << "\n";
    }

    for (int i = 0; i < num_populated_cities; i++) {
        long long currentDropSize = num_drops[i];
        for (long long j = 0; j < currentDropSize; j++) {
            for (int k = 0; k < 3; k++) {
                outfile << drops[i][j][k] << " ";
            }
        }
        outfile << "\n";
    }

    for (int i = 0; i < num_populated_cities; i++) {
        delete[] paths[i];
        for (int j = 0; j < num_drops[i]; j++) {
            delete[] drops[i][j];
        }
        delete[] drops[i];
    }
    delete[] path_size;
    delete[] paths;
    delete[] num_drops;
    delete[] drops;

    outfile.close();
    return 0;
}
