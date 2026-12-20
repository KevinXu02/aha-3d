import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
self.onmessage = async ({ data: url }) => {
  try {
    const { scene } = await loader.loadAsync(url)
    const meshes = new Map(), buffers = new Set()
    scene.traverse(node => {
      if (!node.isMesh) return
      const { index, attributes } = node.geometry
      const key = (node.userData.atlas ? node : node.parent).name + '/' + node.material.name
      const fields = {}
      for (const [name, a] of Object.entries(attributes)) {
        fields[name] = { array: a.array, size: a.itemSize, normalized: a.normalized,
          stride: a.data?.stride, offset: a.offset }
        buffers.add(a.array.buffer)
      }
      if (index) buffers.add(index.array.buffer)
      meshes.set(key, { index: index?.array, fields })
    })
    self.postMessage({ meshes }, [...buffers])
  } catch (error) {
    self.postMessage({ error: error.message })
  }
}
