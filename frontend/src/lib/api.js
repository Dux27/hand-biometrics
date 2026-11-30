export const config = {}

async function request(method, url, body) {
  const options = { method }
  if (body instanceof FormData) {
    options.body = body
  } else if (body) {
    options.headers = { 'Content-Type': 'application/json' }
    options.body = JSON.stringify(body)
  }

  const response = await fetch(url, options)
  const data = await response.json()
  if (!response.ok) throw new Error(data.error ?? 'Błąd serwera.')
  return data
}

export function analyzeFrame(image) {
  const form = new FormData()
  form.append('frame', image)
  return request('POST', '/api/analyze', form)
}

export async function loadConfig() {
  Object.assign(config, await request('GET', '/api/config'))
}

export const getUsers = () => request('GET', '/api/users')
export const deleteUser = (name) => request('DELETE', `/api/users/${encodeURIComponent(name)}`)
export const register = (name, samples) => request('POST', '/api/register', { name, samples })
export const verify = (name, samples) => request('POST', '/api/verify', { name, samples })
export const identify = (samples) => request('POST', '/api/identify', { samples })
